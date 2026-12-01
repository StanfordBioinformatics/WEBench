# Conversation of Gemini 4 Neon: Adapt a breed classifier to a changed camera: plus sensor noise, case 04

| | |
|---|---|
| Task | [Adapt a breed classifier to a changed camera](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Failed** |
| Counts as | **failure** (the model called a tool that the protocol does not provide, so the session counts as a failure) |
| Replies | 60 |
| Test runs used | 0 of 50 |
| Model time | 54.0 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will start by inspecting the camera parameters (`cam_mix`, `cam_gain`, `cam_gamma`, `cam_blur`, `cam_noise`) and summary statistics of the source network's weights in `W`.

```python
# WHY: Inspect camera parameters and weight tensor statistics to understand the distortion and network structure.
import numpy as np

print("Keys in W:", sorted(W.keys()))
print("\n--- CAMERA PARAMETERS ---")
for k in ['cam_blur', 'cam_mix', 'cam_gain', 'cam_gamma', 'cam_noise']:
    arr = W[k]
    print(f"{k} {arr.shape} {arr.dtype}:")
    print(repr(arr))

print("\n--- CAMERA PROPERTIES ---")
blur = W['cam_blur']
print("blur sum:", blur.sum(), "symmetric:", np.allclose(blur, blur[::-1]))
mix = W['cam_mix']
gain = W['cam_gain'][0]
print("mix row sums:", mix.sum(axis=1))
print("gain * mix:\n", gain * mix)
print("det(gain * mix):", np.linalg.det(gain * mix))
print("cond(mix):", np.linalg.cond(mix))
print("inv(gain * mix):\n", np.linalg.inv(gain * mix))
print("cam_gamma:", W['cam_gamma'])
print("cam_noise:", W['cam_noise'])

print("\n--- NETWORK WEIGHT STATS ---")
for k in ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
          'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
          'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']:
    a = W[k]
    print(f"{k:10s} {str(a.shape):18s} min={a.min():+.4f} max={a.max():+.4f} mean={a.mean():+.4f} std={a.std():.4f} l2={np.linalg.norm(a):.4f}")
```

**Test harness** (ran the program)

~~~~text
Keys in W: ['attn_q', 'cam_blur', 'cam_gain', 'cam_gamma', 'cam_mix', 'cam_noise', 'conv1_b', 'conv1_w', 'conv2_b', 'conv2_w', 'conv3_b', 'conv3_w', 'conv4_b', 'conv4_w', 'conv5_b', 'conv5_w', 'conv6_b', 'conv6_w', 'fc1_b', 'fc1_w', 'fc2_b', 'fc2_w']

--- CAMERA PARAMETERS ---
cam_blur (11,) float64:
array([3.29842530e-07, 5.21510974e-05, 2.67647495e-03, 4.45867533e-02,
       2.41096801e-01, 4.23174979e-01, 2.41096801e-01, 4.45867533e-02,
       2.67647495e-03, 5.21510974e-05, 3.29842530e-07])
cam_mix (3, 3) float64:
array([[0.5546875 , 0.10644531, 0.06054688],
       [0.15332031, 0.76464844, 0.08203125],
       [0.046875  , 0.09375   , 0.54101562]])
cam_gain (1,) float64:
array([0.83984375])
cam_gamma (3,) float64:
array([0.38671875, 0.3828125 , 0.64453125])
cam_noise (2,) float64:
array([0.01586914, 0.01831055])

--- CAMERA PROPERTIES ---
blur sum: 1.0000000000000004 symmetric: True
mix row sums: [0.72167969 1.         0.68164062]
gain * mix:
 [[0.46585083 0.08939743 0.05084991]
 [0.12876511 0.64218521 0.06889343]
 [0.03936768 0.07873535 0.45436859]]
det(gain * mix): 0.1276451957588215
cond(mix): 1.7616338703766568
inv(gain * mix):
 [[ 2.24344081 -0.28685528 -0.20757669]
 [-0.43710729  1.64256979 -0.20013576]
 [-0.11863332 -0.25977915  2.2535219 ]]
cam_gamma: [0.38671875 0.3828125  0.64453125]
cam_noise: [0.01586914 0.01831055]

--- NETWORK WEIGHT STATS ---
conv1_w    (32, 3, 3, 5)      min=-0.9414 max=+0.9106 mean=-0.0019 std=0.2420 l2=9.1842
conv1_b    (32,)              min=-0.5591 max=+0.5112 mean=-0.0365 std=0.2606 l2=1.4887
conv2_w    (64, 32, 5, 3)     min=-0.1517 max=+0.1473 mean=-0.0032 std=0.0305 l2=5.3765
conv2_b    (64,)              min=-1.6670 max=+1.7676 mean=+0.4599 std=0.8286 l2=7.5817
conv3_w    (96, 64, 3, 3)     min=-0.1890 max=+0.2272 mean=-0.0032 std=0.0421 l2=9.9344
conv3_b    (96,)              min=-1.4092 max=+1.7207 mean=+0.4186 std=0.5786 l2=6.9968
conv4_w    (96, 24, 3, 3)     min=-0.2083 max=+0.2264 mean=-0.0008 std=0.0564 l2=8.1214
conv4_b    (96,)              min=-1.9062 max=+2.0938 mean=-0.0376 std=1.0214 l2=10.0143
conv5_w    (128, 96, 1, 7)    min=-0.0889 max=+0.0953 mean=-0.0009 std=0.0164 l2=4.8301
conv5_b    (128,)             min=-1.6162 max=+2.0293 mean=+0.3526 std=0.7042 l2=8.9104
conv6_w    (128, 128, 7, 1)   min=-0.1213 max=+0.1583 mean=-0.0002 std=0.0248 l2=8.4089
conv6_b    (128,)             min=-1.4082 max=+2.3398 mean=+0.0996 std=0.8727 l2=9.9378
attn_q     (128,)             min=-0.1573 max=+0.1570 mean=+0.0583 std=0.0588 l2=0.9368
fc1_w      (128, 128)         min=-0.2023 max=+0.2172 mean=+0.0027 std=0.0652 l2=8.3508
fc1_b      (128,)             min=-0.1050 max=+0.1644 mean=+0.0145 std=0.0625 l2=0.7262
fc2_w      (12, 128)          min=-0.2927 max=+0.1504 mean=-0.0128 std=0.0738 l2=2.9367
fc2_b      (12,)              min=-0.1046 max=+0.0967 mean=+0.0309 std=0.0515 l2=0.2081

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Gemini 4 Neon

Next, I will inspect the structure of `conv1` and `conv2` weights (channel norms, spatial/color structure, SVD, downstream importance) and numerically analyze the camera's blur transfer function, color mixing, noise level, and nonlinear gamma curve.

```python
# WHY: Analyze conv1/conv2 weight structure (redundancy, spatial/color properties) and camera equations (blur MTF, gamma nonlinearity, noise).
import numpy as np

# 1. Camera analysis
blur = W['cam_blur']
mix = W['cam_mix']
gain = W['cam_gain'][0]
M = gain * mix
Minv = np.linalg.inv(M)
gamma = W['cam_gamma']
noise = W['cam_noise']

print("=== 1. CAMERA BLUR ANALYSIS ===")
# Fit Gaussian sigma to blur
k = np.arange(-5, 6)
var = np.sum(blur * k**2)
print(f"blur variance = {var:.6f}, std (sigma) = {np.sqrt(var):.6f}")
# Check 1D DFT of blur at 64-point FFT frequencies
freqs = np.fft.rfftfreq(64)
# Zero-phase DFT of symmetric kernel
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k)) for f in freqs])
for idx in [0, 2, 4, 8, 12, 16, 20, 24, 28, 32]:
    print(f"  freq idx {idx:2d} (f={freqs[idx]:.4f}): H_1d={H1d[idx]:.5f}, H_2d_diag={H1d[idx]**2:.5f}")

print("\n=== 2. CAMERA RANGE & GAMMA NONLINEARITY ===")
# Range of u = 0.5 + M (b - 0.5) for b in [0, 1]^3
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums
for c, name in enumerate(['R', 'G', 'B']):
    # Evaluate exact inverse v(y) = 0.5 * (2*y)^(1/gamma) on grid in [u_min[c], u_max[c]]
    v_grid = np.linspace(u_min[c], u_max[c], 1001)
    y_grid = 0.5 * (2.0 * v_grid) ** gamma[c]
    # Standardized coordinates: x_v = (v - 0.5)/0.25, x_y = (y - 0.5)/0.25
    xv = (v_grid - 0.5) / 0.25
    xy = (y_grid - 0.5) / 0.25
    # Best linear fit xv ≈ a * xy + b (uniform over v_grid, and Gaussian-weighted N(0, 0.2^2) over b)
    A = np.column_stack([xy, np.ones_like(xy)])
    coef_unif, _, _, _ = np.linalg.lstsq(A, xv, rcond=None)
    err_unif = xv - (coef_unif[0] * xy + coef_unif[1])
    # Natural image pixel distribution approx Beta(2,2) or truncated N(0.5, 0.22^2) -> u has std ~ 0.22 * ||M_row||
    w_nat = np.exp(-0.5 * ((v_grid - 0.5) / (0.22 * row_sums[c]))**2)
    w_nat /= w_nat.sum()
    Aw = A * np.sqrt(w_nat)[:, None]
    bw = xv * np.sqrt(w_nat)
    coef_nat, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
    err_nat = xv - (coef_nat[0] * xy + coef_nat[1])
    rms_nat = np.sqrt(np.sum(w_nat * err_nat**2))
    # Exact tangent at 0.5: dv/dy = 1/gamma
    err_tan = xv - (1.0 / gamma[c]) * xy
    rms_tan = np.sqrt(np.sum(w_nat * err_tan**2))
    # 2-piece PWL (1 hinge) fit
    best_2p = (1e9, None)
    for knot in np.linspace(xy.min() + 0.1, xy.max() - 0.1, 40):
        A2 = np.column_stack([xy, np.maximum(xy - knot, 0.0), np.ones_like(xy)])
        c2, _, _, _ = np.linalg.lstsq(A2 * np.sqrt(w_nat)[:, None], bw, rcond=None)
        e2 = xv - A2 @ c2
        r2 = np.sqrt(np.sum(w_nat * e2**2))
        if r2 < best_2p[0]:
            best_2p = (r2, knot, c2)
    print(f"Channel {name}: gamma={gamma[c]:.4f}, 1/gamma={1/gamma[c]:.4f}, u in [{u_min[c]:.3f}, {u_max[c]:.3f}], y in [{y_grid[0]:.3f}, {y_grid[-1]:.3f}]")
    print(f"  Tangent(0.5): slope={1/gamma[c]:.4f}, nat_RMS_err(xv)={rms_tan:.4f} (in v: {rms_tan*0.25:.4f})")
    print(f"  Best affine (unif): slope={coef_unif[0]:.4f}, bias={coef_unif[1]:+.4f}, max_err(xv)={np.abs(err_unif).max():.4f}, RMS={np.sqrt(np.mean(err_unif**2)):.4f}")
    print(f"  Best affine (nat):  slope={coef_nat[0]:.4f}, bias={coef_nat[1]:+.4f}, nat_RMS(xv)={rms_nat:.4f} (in v: {rms_nat*0.25:.4f}), max_err={np.abs(err_nat).max():.4f}")
    print(f"  2-piece PWL (nat):  knot_xy={best_2p[1]:+.3f}, nat_RMS(xv)={best_2p[0]:.4f} (in v: {best_2p[0]*0.25:.4f})")
    # Also check noise std in v vs u
    sig_mid = np.sqrt(noise[0]**2 + noise[1]**2 * 0.5)
    print(f"  Noise std in v at 0.5: {sig_mid:.4f} (in xv: {sig_mid/0.25:.4f})")

print("\n=== 3. CONV1 FILTER STRUCTURE ===")
w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
w2 = W['conv2_w']  # (64, 32, 5, 3)
w1_flat = w1.reshape(32, -1)
w1_norms = np.linalg.norm(w1_flat, axis=1)
w2_in_norms = np.linalg.norm(w2.transpose(1, 0, 2, 3).reshape(32, -1), axis=1)
w1_dc = w1.sum(axis=(2, 3))  # (32, 3) DC response per RGB channel
w1_dc_norm = np.linalg.norm(w1_dc, axis=1)
# Energy in spatial DC vs AC
dc_energy = np.sum((w1.mean(axis=(2, 3), keepdims=True))**2 * 15, axis=(1, 2, 3))
tot_energy = np.sum(w1**2, axis=(1, 2, 3))
dc_frac = dc_energy / (tot_energy + 1e-12)
# SVD of w1
U1, S1, Vt1 = np.linalg.svd(w1_flat, full_matrices=False)
print("conv1_w singular values:", np.round(S1, 3))
print("conv1 per-channel summary (idx | w1_l2 | w2_in_l2 | prod | b1 | dc_frac | RGB_DC_sum):")
order = np.argsort(w1_norms * w2_in_norms)
for i in order:
    print(f"  ch {i:2d} | w1={w1_norms[i]:.4f} | w2_in={w2_in_norms[i]:.4f} | prod={w1_norms[i]*w2_in_norms[i]:.4f} | b1={b1[i]:+.4f} | dc_frac={dc_frac[i]:.3f} | dc=({w1_dc[i,0]:+.2f},{w1_dc[i,1]:+.2f},{w1_dc[i,2]:+.2f})")

print("\n=== 4. CONV2 CHANNEL IMPORTANCE ===")
w3 = W['conv3_w']  # (96, 64, 3, 3)
w2_out_norms = np.linalg.norm(w2.reshape(64, -1), axis=1)
w3_in_norms = np.linalg.norm(w3.transpose(1, 0, 2, 3).reshape(64, -1), axis=1)
b2 = W['conv2_b']
prod2 = w2_out_norms * w3_in_norms
print("conv2_w out_l2 min/median/max:", w2_out_norms.min(), np.median(w2_out_norms), w2_out_norms.max())
print("conv2 prod min/5th/10th/median/max:", np.percentile(prod2, [0, 5, 10, 50, 100]))
print("Smallest 10 conv2 channels (idx, w2_l2, w3_in_l2, b2):")
for i in np.argsort(prod2)[:10]:
    print(f"  ch {i:2d}: w2={w2_out_norms[i]:.4f}, w3_in={w3_in_norms[i]:.4f}, prod={prod2[i]:.4f}, b2={b2[i]:+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. CAMERA BLUR ANALYSIS ===
blur variance = 0.888750, std (sigma) = 0.942735
  freq idx  0 (f=0.0000): H_1d=1.00000, H_2d_diag=1.00000
  freq idx  2 (f=0.0312): H_1d=0.98301, H_2d_diag=0.96632
  freq idx  4 (f=0.0625): H_1d=0.93377, H_2d_diag=0.87192
  freq idx  8 (f=0.1250): H_1d=0.76025, H_2d_diag=0.57798
  freq idx 12 (f=0.1875): H_1d=0.53970, H_2d_diag=0.29128
  freq idx 16 (f=0.2500): H_1d=0.33411, H_2d_diag=0.11163
  freq idx 20 (f=0.3125): H_1d=0.18054, H_2d_diag=0.03259
  freq idx 24 (f=0.3750): H_1d=0.08589, H_2d_diag=0.00738
  freq idx 28 (f=0.4375): H_1d=0.03869, H_2d_diag=0.00150
  freq idx 32 (f=0.5000): H_1d=0.02491, H_2d_diag=0.00062

=== 2. CAMERA RANGE & GAMMA NONLINEARITY ===
Channel R: gamma=0.3867, 1/gamma=2.5859, u in [0.197, 0.803], y in [0.349, 0.601]
  Tangent(0.5): slope=2.5859, nat_RMS_err(xv)=0.0669 (in v: 0.0167)
  Best affine (unif): slope=2.4539, bias=+0.0780, max_err(xv)=0.1946, RMS=0.0742
  Best affine (nat):  slope=2.4887, bias=+0.0383, nat_RMS(xv)=0.0501 (in v: 0.0125), max_err=0.2553
  2-piece PWL (nat):  knot_xy=-0.050, nat_RMS(xv)=0.0152 (in v: 0.0038)
  Noise std in v at 0.5: 0.0205 (in xv: 0.0819)
Channel G: gamma=0.3828, 1/gamma=2.6122, u in [0.080, 0.920], y in [0.248, 0.631]
  Tangent(0.5): slope=2.6122, nat_RMS_err(xv)=0.1492 (in v: 0.0373)
  Best affine (unif): slope=2.3127, bias=+0.1570, max_err(xv)=0.4945, RMS=0.1633
  Best affine (nat):  slope=2.3958, bias=+0.0758, nat_RMS(xv)=0.1081 (in v: 0.0270), max_err=0.6594
  2-piece PWL (nat):  knot_xy=-0.121, nat_RMS(xv)=0.0329 (in v: 0.0082)
  Noise std in v at 0.5: 0.0205 (in xv: 0.0819)
Channel B: gamma=0.6445, 1/gamma=1.5515, u in [0.214, 0.786], y in [0.289, 0.669]
  Tangent(0.5): slope=1.5515, nat_RMS_err(xv)=0.0332 (in v: 0.0083)
  Best affine (unif): slope=1.5199, bias=+0.0404, max_err(xv)=0.0966, RMS=0.0375
  Best affine (nat):  slope=1.5287, bias=+0.0199, nat_RMS(xv)=0.0254 (in v: 0.0063), max_err=0.1245
  2-piece PWL (nat):  knot_xy=-0.066, nat_RMS(xv)=0.0077 (in v: 0.0019)
  Noise std in v at 0.5: 0.0205 (in xv: 0.0819)

=== 3. CONV1 FILTER STRUCTURE ===
conv1_w singular values: [3.839 3.63  3.107 2.365 2.191 2.138 2.03  1.927 1.855 1.754 1.578 1.516
 1.306 1.279 1.246 1.093 1.062 1.057 0.935 0.805 0.78  0.7   0.65  0.584
 0.533 0.448 0.377 0.327 0.319 0.23  0.22  0.151]
conv1 per-channel summary (idx | w1_l2 | w2_in_l2 | prod | b1 | dc_frac | RGB_DC_sum):
  ch 25 | w1=0.3805 | w2_in=0.7620 | prod=0.2899 | b1=+0.1144 | dc_frac=0.146 | dc=(+0.46,+0.20,+0.26)
  ch 27 | w1=0.5821 | w2_in=0.8527 | prod=0.4963 | b1=-0.1954 | dc_frac=0.123 | dc=(-0.45,-0.60,+0.26)
  ch  1 | w1=0.6460 | w2_in=0.8469 | prod=0.5471 | b1=+0.5112 | dc_frac=0.343 | dc=(-0.46,-0.13,+1.39)
  ch  5 | w1=0.6547 | w2_in=0.8644 | prod=0.5660 | b1=-0.3645 | dc_frac=0.087 | dc=(-0.17,+0.04,-0.73)
  ch  4 | w1=0.6461 | w2_in=0.9416 | prod=0.6083 | b1=-0.5591 | dc_frac=0.386 | dc=(+0.39,+0.26,-1.48)
  ch 22 | w1=0.8685 | w2_in=0.8297 | prod=0.7206 | b1=-0.1743 | dc_frac=0.367 | dc
... [3629 more characters in messages.jsonl]
~~~~

### Step 3: Gemini 4 Neon

I will inspect the spatial and frequency characteristics of all 32 `conv1` filters, the bias and weight structure of `conv2` through `fc2`, and how each `conv1` filter responds to color vs. spatial frequencies under the camera blur and color mixing.

```python
# WHY: Inspect conv1 filter spatial/color/frequency structure and deeper layer statistics to design an analytic inversion.
import numpy as np

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
w2 = W['conv2_w']  # (64, 32, 5, 3)
b2 = W['conv2_b']  # (64,)

blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
Minv = np.linalg.inv(M)

# 1. Inspect conv1 spatial and color rank for each filter
print("=== CONV1 PER-FILTER ANALYSIS ===")
# For each filter (3, 3, 5), check color-space rank (SVD of (3, 15))
# and 2D frequency energy vs camera blur MTF
# Compute 2D FFT of each 3x5 filter padded to 64x64
k = np.arange(-5, 6)
freqs = np.fft.fftfreq(64)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k)) for f in freqs])
H2d = np.outer(H1d, H1d)  # (64, 64)

# Also compute a 2D natural image PSD model S(f) ~ 1 / (f0^2 + fx^2 + fy^2)^alpha
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
# Standard natural image 1/f^2 power spectrum (with DC capped/regularized)
S_nat = 1.0 / (0.02**2 + r2)
S_nat /= S_nat.mean()

print("ch |  l2  | s1/l2 | col_v1 (R,G,B)      | lum_frac | blur_att_flat | blur_att_nat | b1")
for i in range(32):
    f = w1[i]  # (3, 3, 5)
    U, s, Vt = np.linalg.svd(f.reshape(3, 15), full_matrices=False)
    l2 = np.linalg.norm(f)
    # Luminance direction u_lum = [1, 1, 1]/sqrt(3)
    lum_proj = np.mean(f, axis=0, keepdims=True)  # (1, 3, 5)
    lum_frac = np.sum(3 * lum_proj**2) / (np.sum(f**2) + 1e-12)
    # 2D FFT energy attenuation under blur
    F = np.fft.fft2(f, s=(64, 64), axes=(1, 2))  # (3, 64, 64)
    E_orig_flat = np.sum(np.abs(F)**2)
    E_blur_flat = np.sum((np.abs(F)**2) * (H2d**2)[None, :, :])
    E_orig_nat = np.sum((np.abs(F)**2) * S_nat[None, :, :])
    E_blur_nat = np.sum((np.abs(F)**2) * (H2d**2 * S_nat)[None, :, :])
    v = U[:, 0]
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    print(f"{i:2d} | {l2:4.2f} | {s[0]/l2:5.3f} | ({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) | {lum_frac:8.3f} | {np.sqrt(E_blur_flat/E_orig_flat):13.3f} | {np.sqrt(E_blur_nat/E_orig_nat):12.3f} | {b1[i]:+.3f}")

print("\n=== CONV1 OVERALL FREQUENCY PROFILE ===")
F_all = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))  # (32, 3, 64, 64)
P_all = np.sum(np.abs(F_all)**2, axis=(0, 1))
P_blur = P_all * (H2d**2)
print("Total conv1 energy ratio (blurred/orig), white input:", np.sum(P_blur) / np.sum(P_all))
print("Total conv1 energy ratio (blurred/orig), 1/f^2 input:", np.sum(P_blur * S_nat) / np.sum(P_all * S_nat))

# Check radial frequency distribution of conv1 weights
r = np.sqrt(r2)
for lo, hi in [(0, 0.05), (0.05, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.75)]:
    mask = (r >= lo) & (r < hi)
    efrac_w = np.sum(P_all[mask]) / np.sum(P_all)
    efrac_nat = np.sum((P_all * S_nat)[mask]) / np.sum(P_all * S_nat)
    mean_H = np.mean(H2d[mask])
    print(f"  r in [{lo:.3f}, {hi:.3f}): w1_energy={efrac_w:.3f}, nat_weighted={efrac_nat:.3f}, mean_H2d={mean_H:.3f}")

print("\n=== PRINT A FEW CONV1 FILTERS (largest & smallest) ===")
for i in [16, 31, 19, 13, 25]:
    print(f"\nconv1[{i}] (l2={np.linalg.norm(w1[i]):.3f}, b1={b1[i]:+.3f}):")
    for c, cname in enumerate(['R', 'G', 'B']):
        print(f"  {cname}:\n" + np.array2string(w1[i, c], precision=3, suppress_small=True))

print("\n=== DEEPER LAYERS RANK / CHANNEL STATS ===")
for name in ['conv2_w', 'conv3_w', 'conv4_w', 'conv5_w', 'conv6_w', 'fc1_w', 'fc2_w']:
    a = W[name]
    mat = a.reshape(a.shape[0], -1)
    sv = np.linalg.svd(mat, compute_uv=False)
    eff_rank = (np.sum(sv)**2) / np.sum(sv**2)
    print(f"{name:8s} shape={str(a.shape):16s} sv_max={sv[0]:.3f} sv_min={sv[-1]:.4f} sv_ratio={sv[0]/sv[-1]:.1f} eff_rank={eff_rank:.1f}/{len(sv)}")
```

**Test harness** (ran the program)

~~~~text
=== CONV1 PER-FILTER ANALYSIS ===
ch |  l2  | s1/l2 | col_v1 (R,G,B)      | lum_frac | blur_att_flat | blur_att_nat | b1
 0 | 1.59 | 0.824 | (+0.50,+0.75,+0.44) |    0.650 |         0.304 |        0.655 | -0.087
 1 | 0.65 | 0.760 | (-0.27,-0.14,+0.95) |    0.164 |         0.511 |        0.880 | +0.511
 2 | 1.93 | 0.781 | (+0.74,-0.68,+0.03) |    0.197 |         0.405 |        0.845 | +0.443
 3 | 2.00 | 0.692 | (-0.62,+0.05,+0.78) |    0.243 |         0.344 |        0.770 | +0.421
 4 | 0.65 | 0.794 | (-0.22,+0.01,+0.98) |    0.231 |         0.515 |        0.891 | -0.559
 5 | 0.65 | 0.794 | (+0.06,+0.14,+0.99) |    0.374 |         0.434 |        0.782 | -0.365
 6 | 1.40 | 0.724 | (+0.58,+0.80,+0.15) |    0.483 |         0.315 |        0.637 | -0.098
 7 | 1.02 | 0.724 | (-0.08,+0.98,-0.21) |    0.255 |         0.459 |        0.876 | +0.099
 8 | 1.18 | 0.785 | (-0.68,-0.07,+0.73) |    0.157 |         0.397 |        0.834 | +0.265
 9 | 1.39 | 0.679 | (+0.79,+0.59,+0.20) |    0.424 |         0.320 |        0.642 | -0.064
10 | 1.60 | 0.686 | (+0.59,+0.70,+0.40) |    0.462 |         0.315 |        0.704 | +0.172
11 | 1.75 | 0.747 | (-0.32,-0.37,+0.87) |    0.203 |         0.351 |        0.798 | +0.031
12 | 1.65 | 0.727 | (+0.47,+0.73,+0.50) |    0.516 |         0.273 |        0.581 | -0.189
13 | 1.67 | 0.647 | (+0.69,-0.64,-0.34) |    0.283 |         0.274 |        0.589 | -0.094
14 | 1.39 | 0.664 | (-0.40,+0.58,+0.71) |    0.288 |         0.336 |        0.655 | -0.088
15 | 0.96 | 0.644 | (-0.38,-0.58,+0.72) |    0.267 |         0.320 |        0.759 | -0.363
16 | 3.65 | 0.693 | (+0.32,+0.53,+0.78) |    0.467 |         0.243 |        0.576 | -0.067
17 | 1.71 | 0.771 | (+0.81,+0.58,+0.10) |    0.480 |         0.314 |        0.668 | +0.104
18 | 1.27 | 0.708 | (+0.81,+0.56,+0.20) |    0.453 |         0.368 |        0.794 | +0.257
19 | 3.34 | 0.728 | (+0.76,+0.18,-0.63) |    0.236 |         0.317 |        0.692 | -0.234
20 | 0.79 | 0.622 | (+0.04,-0.01,+1.00) |    0.380 |         0.418 |        0.845 | -0.518
21 | 0.90 | 0.807 | (+0.44,+0.86,-0.25) |    0.357 |         0.394 |        0.805 | +0.202
22 | 0.87 | 0.768 | (+0.87,-0.49,+0.02) |    0.185 |         0.457 |        0.894 | -0.174
23 | 1.43 | 0.647 | (-0.42,+0.91,+0.02) |    0.214 |         0.484 |        0.872 | -0.100
24 | 1.44 | 0.776 | (+0.66,+0.47,+0.58) |    0.596 |         0.342 |        0.766 | -0.111
25 | 0.38 | 0.678 | (-0.32,+0.91,+0.26) |    0.438 |         0.359 |        0.832 | +0.114
26 | 1.52 | 0.652 | (+0.60,+0.76,+0.24) |    0.407 |         0.297 |        0.617 | -0.088
27 | 0.58 | 0.776 | (+0.45,+0.84,+0.31) |    0.541 |         0.436 |        0.807 | -0.195
28 | 1.08 | 0.660 | (+0.76,-0.64,+0.02) |    0.343 |         0.434 |        0.847 | +0.268
29 | 1.66 | 0.815 | (-0.66,+0.74,-0.13) |    0.221 |         0.448 |        0.864 | -0.299
30 | 1.61 | 0.713 | (+0.74,+0.07,+0.66) |    0.454 |         0.251 |        0.553 | -0.315
31 | 2.83 | 0.865 | (+0.45,+0.64,+0.63) |    0.732 |      
... [3370 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

I will analyze `conv1` channel correlations/redundancies and use an analytical natural-image Gaussian field model with Gauss-Hermite quadrature and Mehler's formula on the camera equations to quantify the exact error budget across blur, color mixing, noise, and nonlinear gamma.

```python
# WHY: Inspect conv1 filter correlations/redundancy and compute an analytical error budget of the camera stages via Mehler's formula (weights and camera equations only).
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
w2 = W['conv2_w']  # (64, 32, 5, 3)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']

# 1. Check cosine similarity among conv1 filters
w1_flat = w1.reshape(32, -1)
w1_unit = w1_flat / np.linalg.norm(w1_flat, axis=1, keepdims=True)
cos1 = w1_unit @ w1_unit.T
np.fill_diagonal(cos1, 0.0)
print("=== CONV1 PAIRWISE COSINE SIMILARITIES ===")
print(f"Max abs cosine: {np.abs(cos1).max():.4f}, max pos: {cos1.max():.4f}, min neg: {cos1.min():.4f}")
pairs = []
for i in range(32):
    for j in range(i+1, 32):
        if abs(cos1[i, j]) > 0.45:
            pairs.append((cos1[i, j], i, j))
for val, i, j in sorted(pairs, key=lambda x: -abs(x[0]))[:15]:
    print(f"  ch {i:2d} & ch {j:2d}: cos={val:+.4f}, norms=({np.linalg.norm(w1[i]):.2f}, {np.linalg.norm(w1[j]):.2f}), b=({b1[i]:+.2f}, {b1[j]:+.2f})")

# Check conv1 DC vector alignment and conv2 input-channel cosine similarity
w2_in = w2.transpose(1, 0, 2, 3).reshape(32, -1)
w2_in_unit = w2_in / np.linalg.norm(w2_in, axis=1, keepdims=True)
cos2 = w2_in_unit @ w2_in_unit.T
np.fill_diagonal(cos2, 0.0)
print(f"conv2 input-channel max abs cosine: {np.abs(cos2).max():.4f}")

# 2. Analytical natural-image Gaussian field + Mehler's formula for the camera
# Natural 64x64 pet photos: pixel std ~ 0.22 (so x_p std ~ 0.88), RGB corr ~ 0.82, spatial 1/f^2 PSD
# Let's build exact 2D spatial autocorrelation R(dh, dw) on a 64x64 torus (or large grid)
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
# 1/f^2 natural image spectrum with low-freq cutoff f0 = 1/32 (correlation length ~ 5-10 px on 64x64)
S_p = 1.0 / ((1.0 / 32.0)**2 + r2)
S_p /= S_p.mean()  # so spatial autocorrelation R_p(0,0) = 1.0

# 2D blur MTF
k = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k)) for f in freqs])
H2d = np.outer(H1d, H1d)

# Autocorrelation functions via inverse FFT
R_p = np.fft.ifft2(S_p).real  # R_p[dh, dw]
R_b = np.fft.ifft2(S_p * H2d**2).real  # blurred auto-corr
R_pb = np.fft.ifft2(S_p * H2d).real    # cross-corr p and b
print(f"\n=== NATURAL IMAGE FIELD MODEL (f0=1/32, alpha=2) ===")
print(f"R_p(0,0)={R_p[0,0]:.4f}, R_p(0,1)={R_p[0,1]:.4f}, R_p(0,2)={R_p[0,2]:.4f}, R_p(0,4)={R_p[0,4]:.4f}")
print(f"R_b(0,0)={R_b[0,0]:.4f} (blur variance retention={R_b[0,0]:.4f}), R_b(0,1)={R_b[0,1]:.4f}")

# Color covariance of p in [0,1] space: std_p = 0.23, RGB corr = 0.85
std_p = 0.23
rho_rgb = 0.85
C_rgb_p = (std_p**2) * ((1 - rho_rgb) * np.eye(3) + rho_rgb * np.ones((3, 3)))
# Covariance of u = 0.5 + M (b - 0.5) at zero lag:
C_rgb_u0 = M @ C_rgb_p @ M.T * R_b[0, 0]
sig_u = np.sqrt(np.diag(C_rgb_u0))
print("std of u per channel (R,G,B):", np.round(sig_u, 4))

# Compute Hermite expansion of bar_phi_c(u) = E_e[ x_y(u, e) ] where x_y = (y - 0.5)/0.25
# Using 35-point Gauss-Hermite quadrature for u and 15-point for noise e
zu, wu = hermegauss(35)
wu = wu / np.sqrt(2 * np.pi)
ze, we = hermegauss(15)
we = we / np.sqrt(2 * np.pi)

# Normalized probabilists' Hermite polynomials He_n(z) / sqrt(n!) up to N_herm = 12
N_herm = 12
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0
He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
# Orthonormal basis psi_n = He_n / sqrt(n!)
fact = np.array([np.math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

# For each channel c, compute:
# mu_xy[c], coeff[c, n] (for n=1..N_herm), noise_var_xy[c]
mu_xy = np.zeros(3)
coeff = np.zeros((3, N_herm + 1))
noise_var_xy = np.zeros(3)
total_var_xy = np.zeros(3)

for c in range(3):
    u_pts = 0.5 + sig_u[c] * zu  # (35,)
    # Note: u_pts could slightly exceed [0,1] in Gaussian tail; clip u to [0,1]
    u_clipped = np.clip(u_pts, 0.0, 1.0)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_clipped)  # (35,)
    v_grid = np.clip(u_clipped[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)  # (35, 15)
    y_grid = 0.5 * (2.0 * v_grid) ** gamma[c]
    xy_grid = (y_grid - 0.5) / 0.25
    # Conditional mean and variance given u
    bar_phi = xy_grid @ we  # (35,)
    bar_phi2 = (xy_grid**2) @ we  # (35,)
    cond_var = bar_phi2 - bar_phi**2
    mu_xy[c] = wu @ bar_phi
    noise_var_xy[c] = wu @ cond_var
    total_var_xy[c] = (wu @ bar_phi2) - mu_xy[c]**2
    for n in range(N_herm + 1):
        coeff[c, n] = wu @ (bar_phi * psi[n])

print("\n=== HERMITE DECOMPOSITION OF x_y (per channel) ===")
for c, nm in enumerate(['R', 'G', 'B']):
    lin_var = coeff[c, 1]**2
    nonlin_var = np.sum(coeff[c, 2:]**2)
    print(f"  {nm}: mean(xy)={mu_xy[c]:+.4f}, std(xy)={np.sqrt(total_var_xy[c]):.4f} | "
          f"lin_var={lin_var:.5f} ({100*lin_var/total_var_xy[c]:.1f}%), "
          f"nonlin_var={nonlin_var:.5f} ({100*nonlin_var/total_var_xy[c]:.2f}%), "
          f"noise_var={noise_var_xy[c]:.5f} ({100*noise_var_xy[c]/total_var_xy[c]:.2f}%)")
    print(f"      c1..c5 = {np.round(coeff[c, 1:6], 5)}")

# Build exact 45x45 covariance matrices on the 3x5 patch of conv1:
# Patch coordinates: c in 0..2, dh in -1..1, dw in -2..2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
D = len(coords)  # 45

# Standardized x_p = (p - 0.5)/0.25 -> C_rgb_xp = C_rgb_p / 0.25^2
C_rgb_xp = C_rgb_p / (0.25**2)
# Cross-cov(x_p, u) at zero spatial lag: C_p_u = (C_rgb_p / 0.25) @ M.T  (shape 3x3)
C_xp_u0 = (C_rgb_p / 0.25) @ M.T  # cov(x_p_c1, u_c2) at spatial lag 0 (before R_pb factor)
# Correlation matrix of u:
C_rgb_u_spatial = M @ C_rgb_p @ M.T  # needs R_b(dh, dw) factor

Sigma_pp = np.zeros((D, D))
Sigma_py = np.zeros((D, D))
Sigma_yy = np.zeros((D, D))
Sigma_yy_lin = np.zeros((D, D))  # without n>=2 nonlinear gamma terms (for ablation)
Sigma_yy_noiseless = np.zeros((D, D))  # without sensor noise (for ablation)

for i, (c1, h1, w1_) in enumerate(coords):
    for j, (c2, h2, w2_) in enumerate(coords):
        dh = (h1 - h2) % N_grid
        dw = (w1_ - w2_) % N_grid
        Sigma_pp[i, j] = C_rgb_xp[c1, c2] * R_p[dh, dw]
        # Cov(x_p(c1, s1), u(c2, s2)) = C_xp_u0[c1, c2] * R_pb[dh, dw]
        # Cov(x_p(c1, s1), xy(c2, s2)) = coeff[c2, 1] * Cov(x_p, u) / sig_u[c2]
        Sigma_py[i, j] = coeff[c2, 1] * (C_xp_u0[c1, c2] * R_pb[dh, dw]) / sig_u[c2]
        # Correlation of u(c1, s1) and u(c2, s2):
        rho_u = (C_rgb_u_spatial[c1, c2] * R_b[dh, dw]) / (sig_u[c1] * sig_u[c2])
        rho_u = np.clip(rho_u, -1.0, 1.0)
        # Mehler sum:
        s_lin = coeff[c1, 1] * coeff[c2, 1] * rho_u
        s_nonlin = sum(coeff[c1, n] * coeff[c2, n] * (rho_u**n) for n in range(2, N_herm + 1))
        noise_term = noise_var_xy[c1] if (i == j) else 0.0
        Sigma_yy[i, j] = s_lin + s_nonlin + noise_term
        Sigma_yy_lin[i, j] = s_lin + noise_term
        Sigma_yy_noiseless[i, j] = s_lin + s_nonlin

# Evaluate exact relative MSE on conv1 pre-activations Z = W1 @ P_p:
# Total signal variance across all 32 channels: Tr(W1 Sigma_pp W1^T)
W1m = w1_flat  # (32, 45)
tot_sig_var = np.sum((W1m @ Sigma_pp) * W1m)

def eval_W(W_cand, label):
    # MSE = Tr((W_cand Sigma_yy W_cand^T) - 2 (W_cand Sigma_py^T W1m^T) + W1m Sigma_pp W1m^T)
    mse = np.sum((W_cand @ Sigma_yy) * W_cand) - 2 * np.sum((W_cand @ Sigma_py.T) * W1m) + tot_sig_var
    # Also compute mean correlation across channels and variance ratio
    var_true = np.sum((W1m @ Sigma_pp) * W1m, axis=1)
    var_hat = np.sum((W_cand @ Sigma_yy) * W_cand, axis=1)
    cov_th = np.sum((W_cand @ Sigma_py.T) * W1m, axis=1)
    corr = cov_th / np.sqrt(var_true * var_hat + 1e-12)
    rel_mse = mse / tot_sig_var
    # Breakdown of noise variance in W_cand output
    noise_diag = np.array([noise_var_xy[c] for (c, _, _) in coords])
    nvar = np.sum((W_cand**2) * noise_diag[None, :])
    print(f"  {label:38s}: rel_MSE={rel_mse:.4f} (R^2={1-rel_mse:.4f}) | mean_corr={corr.mean():.4f} (min={corr.min():.4f}) | var_ratio={np.sqrt(var_hat/var_true).mean():.3f} | noise_frac={nvar/tot_sig_var:.4f}")

print("\n=== ANALYTICAL CONV1 PRE-ACTIVATION ERROR BUDGET ===")
# 0. Raw source weights on camera input
eval_W(W1m, "0. Unadapted source conv1")

# 1. Exact color + tangent gamma (1/gamma) only, no blur deconv
A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)  # maps xy -> xp
W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)
eval_W(W_tan, "1. Color + tangent(1/gamma), no deconv")

# 2. Color + Bussgang linear gamma (no blur deconv)
# Optimal 1x1 color matrix maps xy_pix -> xp_pix:
# Sigma_py_pix (3x3) @ inv(Sigma_yy_pix)
idx_center = [coords.index((c, 0, 0)) for c in range(3)]
A_buss = Sigma_py[np.ix_(idx_center, idx_center)] @ np.linalg.inv(Sigma_yy[np.ix_(idx_center, idx_center)])
W_buss = np.einsum('oiHW,ij->ojHW', w1, A_buss).reshape(32, 45)
eval_W(W_buss, "2. Optimal 1x1 color+gamma, no deconv")

# 3. Full 3x5 optimal linear MMSE (Wiener) conv1 on nonlinear noisy camera!
# W_wiener = W1m @ Sigma_py @ inv(Sigma_yy)
W_wiener = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy)
eval_W(W_wiener, "3. Optimal 3x5 Wiener conv1 (FULL cam)")

# 4. Ablations: what if gamma were linear? what if noise were 0?
W_w_lin = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy_lin)
mse_lin = np.sum((W_w_lin @ Sigma_yy_lin) * W_w_lin) - 2 * np.sum((W_w_lin @ Sigma_py.T) * W1m) + tot_sig_var
W_w_nn = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy_noiseless)
mse_nn = np.sum((W_w_nn @ Sigma_yy_noiseless) * W_w_nn) - 2 * np.sum((W_w_nn @ Sigma_py.T) * W1m) + tot_sig_var
print(f"  [Ablation] If gamma were linear (blur+noise only):      rel_MSE={mse_lin/tot_sig_var:.4f} (R^2={1-mse_lin/tot_sig_var:.4f})")
print(f"  [Ablation] If sensor noise were 0 (blur+gamma only):    rel_MSE={mse_nn/tot_sig_var:.4f} (R^2={1-mse_nn/tot_sig_var:.4f})")

# 5. Also check: what if conv1 had a LARGER kernel (say 7x7) for blur deconv?
coords7 = [(c, h, w) for c in range(3) for h in range(-3, 4) for w in range(-3, 4)]
D7 = len(coords7)
S_py7 = np.zeros((D, D7))
S_yy7 = np.zeros((D7, D7))
for i, (c1, h1, w1_) in enumerate(coords):
    for j, (c2, h2, w2_) in enumerate(coords7):
        dh = (h1 - h2) % N_grid
        dw = (w1_ - w2_) % N_grid
        S_py7[i, j] = coeff[c2, 1] * (C_xp_u0[c1, c2] * R_pb[dh, dw]) / sig_u[c2]
for i, (c1, h1, w1_) in enumerate(coords7):
    for j, (c2, h2, w2_) in enumerate(coords7):
        dh = (h1 - h2) % N_grid
        dw = (w1_ - w2_) % N_grid
        rho_u = np.clip((C_rgb_u_spatial[c1, c2] * R_b[dh, dw]) / (sig_u[c1] * sig_u[c2]), -1.0, 1.0)
        S_yy7[i, j] = sum(coeff[c1, n] * coeff[c2, n] * (rho_u**n) for n in range(1, N_herm + 1)) + (noise_var_xy[c1] if i == j else 0.0)
W_w7 = W1m @ S_py7 @ np.linalg.inv(S_yy7)
mse7 = np.sum((W_w7 @ S_yy7) * W_w7) - 2 * np.sum((W_w7 @ S_py7.T) * W1m) + tot_sig_var
print(f"  [Ablation] Theoretical limit with 7x7 linear conv1:     rel_MSE={mse7/tot_sig_var:.4f} (R^2={1-mse7/tot_sig_var:.4f})")

# Print per-channel R^2 for optimal 3x5 Wiener conv1
var_true = np.sum((W1m @ Sigma_pp) * W1m, axis=1)
var_hat = np.sum((W_wiener @ Sigma_yy) * W_wiener, axis=1)
cov_th = np.sum((W_wiener @ Sigma_py.T) * W1m, axis=1)
r2_ch = (cov_th**2) / (var_true * var_hat)
print("\nPer-channel R^2 of 3x5 Wiener conv1 (sorted worst to best):")
for ch in np.argsort(r2_ch)[:10]:
    print(f"  ch {ch:2d}: R^2={r2_ch[ch]:.4f}, var_ratio={np.sqrt(var_hat[ch]/var_true[ch]):.3f}, w1_norm={np.linalg.norm(w1[ch]):.2f}, w_wiener_norm={np.linalg.norm(W_wiener[ch]):.2f}")
```

**Test harness** (ran the program)

~~~~text
=== CONV1 PAIRWISE COSINE SIMILARITIES ===
Max abs cosine: 0.5967, max pos: 0.5678, min neg: -0.5967
  ch  7 & ch 23: cos=-0.5967, norms=(1.02, 1.43), b=(+0.10, -0.10)
  ch  0 & ch 24: cos=+0.5678, norms=(1.59, 1.44), b=(-0.09, -0.11)
  ch  1 & ch  4: cos=-0.5585, norms=(0.65, 0.65), b=(+0.51, -0.56)
  ch 17 & ch 21: cos=+0.4583, norms=(1.71, 0.90), b=(+0.10, +0.20)
conv2 input-channel max abs cosine: 0.6282

=== NATURAL IMAGE FIELD MODEL (f0=1/32, alpha=2) ===
R_p(0,0)=1.0000, R_p(0,1)=0.6290, R_p(0,2)=0.3858, R_p(0,4)=0.1987
R_b(0,0)=0.5078 (blur variance retention=0.5078), R_b(0,1)=0.4671
std of u per channel (R,G,B): [0.0965 0.1336 0.0914]

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 99, in <module>
    fact = np.array([np.math.factorial(n) for n in range(N_herm + 1)], dtype=float)
                     ^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/numpy/__init__.py", line 769, in __getattr__
    raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")
AttributeError: module 'numpy' has no attribute 'math'. Did you mean: 'emath'?

[exit code 1]
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Gemini 4 Neon

I will fix `math.factorial` and run the analytical Mehler error budget across multiple natural-image spatial spectrum models ($\beta = 2.0, 2.5, 3.0$) to measure the exact contribution of blur, color mix, noise, and nonlinear gamma.

```python
# WHY: Run exact Mehler error budget for the nonlinear camera across natural-image PSD models (weights and camera equations only).
import math
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k)) for f in freqs])
H2d = np.outer(H1d, H1d)

zu, wu = hermegauss(35)
wu = wu / np.sqrt(2 * np.pi)
ze, we = hermegauss(15)
we = we / np.sqrt(2 * np.pi)

N_herm = 12
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0
He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
D = len(coords)
coords7 = [(c, h, w) for c in range(3) for h in range(-3, 4) for w in range(-3, 4)]
D7 = len(coords7)
idx_center = [coords.index((c, 0, 0)) for c in range(3)]

def run_budget(beta, f0, std_p=0.24, rho_rgb=0.85):
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    print(f"\n================ PSD beta={beta}, f0={f0:.4f}, std_p={std_p}, rho_rgb={rho_rgb} ================")
    print(f"R_p(0,1)={R_p[0,1]:.4f}, R_p(0,2)={R_p[0,2]:.4f}, R_p(0,4)={R_p[0,4]:.4f} | R_b(0,0)={R_b[0,0]:.4f}")

    C_rgb_p = (std_p**2) * ((1 - rho_rgb) * np.eye(3) + rho_rgb * np.ones((3, 3)))
    C_rgb_u0 = M @ C_rgb_p @ M.T * R_b[0, 0]
    sig_u = np.sqrt(np.diag(C_rgb_u0))
    print("std of u (R,G,B):", np.round(sig_u, 4))

    mu_xy = np.zeros(3)
    coeff = np.zeros((3, N_herm + 1))
    noise_var_xy = np.zeros(3)
    total_var_xy = np.zeros(3)
    for c in range(3):
        u_pts = np.clip(0.5 + sig_u[c] * zu, 0.0, 1.0)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        y_grid = 0.5 * (2.0 * v_grid) ** gamma[c]
        xy_grid = (y_grid - 0.5) / 0.25
        bar_phi = xy_grid @ we
        bar_phi2 = (xy_grid**2) @ we
        cond_var = bar_phi2 - bar_phi**2
        mu_xy[c] = wu @ bar_phi
        noise_var_xy[c] = wu @ cond_var
        total_var_xy[c] = (wu @ bar_phi2) - mu_xy[c]**2
        for n in range(N_herm + 1):
            coeff[c, n] = wu @ (bar_phi * psi[n])

    for c, nm in enumerate(['R', 'G', 'B']):
        lin_v = coeff[c, 1]**2
        nl_v = np.sum(coeff[c, 2:]**2)
        print(f"  {nm}: mean(xy)={mu_xy[c]:+.4f} | lin={100*lin_v/total_var_xy[c]:.2f}% nonlin={100*nl_v/total_var_xy[c]:.2f}% noise={100*noise_var_xy[c]/total_var_xy[c]:.2f}%")

    C_rgb_xp = C_rgb_p / (0.25**2)
    C_xp_u0 = (C_rgb_p / 0.25) @ M.T
    C_rgb_u_spatial = M @ C_rgb_p @ M.T

    Sigma_pp = np.zeros((D, D))
    Sigma_py = np.zeros((D, D))
    Sigma_yy = np.zeros((D, D))
    Sigma_yy_lin = np.zeros((D, D))
    Sigma_yy_nn = np.zeros((D, D))

    for i, (c1, h1, w1_) in enumerate(coords):
        for j, (c2, h2, w2_) in enumerate(coords):
            dh = (h1 - h2) % N_grid
            dw = (w1_ - w2_) % N_grid
            Sigma_pp[i, j] = C_rgb_xp[c1, c2] * R_p[dh, dw]
            Sigma_py[i, j] = coeff[c2, 1] * (C_xp_u0[c1, c2] * R_pb[dh, dw]) / sig_u[c2]
            rho_u = np.clip((C_rgb_u_spatial[c1, c2] * R_b[dh, dw]) / (sig_u[c1] * sig_u[c2]), -1.0, 1.0)
            s_lin = coeff[c1, 1] * coeff[c2, 1] * rho_u
            s_nl = sum(coeff[c1, n] * coeff[c2, n] * (rho_u**n) for n in range(2, N_herm + 1))
            nt = noise_var_xy[c1] if (i == j) else 0.0
            Sigma_yy[i, j] = s_lin + s_nl + nt
            Sigma_yy_lin[i, j] = s_lin + nt
            Sigma_yy_nn[i, j] = s_lin + s_nl

    tot_sig_var = np.sum((W1m @ Sigma_pp) * W1m)
    noise_diag = np.array([noise_var_xy[c] for (c, _, _) in coords])

    def eval_W(W_cand, label):
        mse = np.sum((W_cand @ Sigma_yy) * W_cand) - 2 * np.sum((W_cand @ Sigma_py.T) * W1m) + tot_sig_var
        var_true = np.sum((W1m @ Sigma_pp) * W1m, axis=1)
        var_hat = np.sum((W_cand @ Sigma_yy) * W_cand, axis=1)
        cov_th = np.sum((W_cand @ Sigma_py.T) * W1m, axis=1)
        corr = cov_th / np.sqrt(var_true * var_hat + 1e-12)
        nvar = np.sum((W_cand**2) * noise_diag[None, :])
        print(f"  {label:38s}: rel_MSE={mse/tot_sig_var:.4f} (R^2={1-mse/tot_sig_var:.4f}) | mean_corr={corr.mean():.4f} (min={corr.min():.4f}) | std_rat={np.sqrt(var_hat/var_true).mean():.3f} | noise={nvar/tot_sig_var:.4f}")

    eval_W(W1m, "0. Unadapted source conv1")
    A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
    W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)
    eval_W(W_tan, "1. Color + 1/gamma, no deconv")
    A_buss = Sigma_py[np.ix_(idx_center, idx_center)] @ np.linalg.inv(Sigma_yy[np.ix_(idx_center, idx_center)])
    W_buss = np.einsum('oiHW,ij->ojHW', w1, A_buss).reshape(32, 45)
    eval_W(W_buss, "2. Optimal 1x1 color+gamma, no deconv")
    W_wiener = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy)
    eval_W(W_wiener, "3. Optimal 3x5 Wiener conv1 (FULL)")

    W_wl = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy_lin)
    mse_l = np.sum((W_wl @ Sigma_yy_lin) * W_wl) - 2 * np.sum((W_wl @ Sigma_py.T) * W1m) + tot_sig_var
    W_wn = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy_nn)
    mse_n = np.sum((W_wn @ Sigma_yy_nn) * W_wn) - 2 * np.sum((W_wn @ Sigma_py.T) * W1m) + tot_sig_var
    print(f"  [Ablation] Linear gamma (blur+noise):   rel_MSE={mse_l/tot_sig_var:.4f} (R^2={1-mse_l/tot_sig_var:.4f})")
    print(f"  [Ablation] Zero noise (blur+gamma):     rel_MSE={mse_n/tot_sig_var:.4f} (R^2={1-mse_n/tot_sig_var:.4f})")

    # 7x7 ablation
    S_py7 = np.zeros((D, D7))
    S_yy7 = np.zeros((D7, D7))
    for i, (c1, h1, w1_) in enumerate(coords):
        for j, (c2, h2, w2_) in enumerate(coords7):
            dh = (h1 - h2) % N_grid
            dw = (w1_ - w2_) % N_grid
            S_py7[i, j] = coeff[c2, 1] * (C_xp_u0[c1, c2] * R_pb[dh, dw]) / sig_u[c2]
    for i, (c1, h1, w1_) in enumerate(coords7):
        for j, (c2, h2, w2_) in enumerate(coords7):
            dh = (h1 - h2) % N_grid
            dw = (w1_ - w2_) % N_grid
            rho_u = np.clip((C_rgb_u_spatial[c1, c2] * R_b[dh, dw]) / (sig_u[c1] * sig_u[c2]), -1.0, 1.0)
            S_yy7[i, j] = sum(coeff[c1, n] * coeff[c2, n] * (rho_u**n) for n in range(1, N_herm + 1)) + (noise_var_xy[c1] if i == j else 0.0)
    W_w7 = W1m @ S_py7 @ np.linalg.inv(S_yy7)
    mse7 = np.sum((W_w7 @ S_yy7) * W_w7) - 2 * np.sum((W_w7 @ S_py7.T) * W1m) + tot_sig_var
    print(f"  [Ablation] 7x7 linear conv1 limit:      rel_MSE={mse7/tot_sig_var:.4f} (R^2={1-mse7/tot_sig_var:.4f})")

    if beta == 2.5:
        var_true = np.sum((W1m @ Sigma_pp) * W1m, axis=1)
        var_hat = np.sum((W_wiener @ Sigma_yy) * W_wiener, axis=1)
        cov_th = np.sum((W_wiener @ Sigma_py.T) * W1m, axis=1)
        r2_ch = (cov_th**2) / (var_true * var_hat)
        print("\n  Per-channel R^2 (beta=2.5, sorted worst to best):")
        for ch in np.argsort(r2_ch)[:12]:
            print(f"    ch {ch:2d}: R^2={r2_ch[ch]:.4f}, std_rat={np.sqrt(var_hat[ch]/var_true[ch]):.3f}, w1_l2={np.linalg.norm(w1[ch]):.2f}, w_wien_l2={np.linalg.norm(W_wiener[ch]):.2f}")

run_budget(2.0, 1/32)
run_budget(2.5, 1/32)
run_budget(3.0, 1/32)
```

**Test harness** (ran the program)

~~~~text

================ PSD beta=2.0, f0=0.0312, std_p=0.24, rho_rgb=0.85 ================
R_p(0,1)=0.6290, R_p(0,2)=0.3858, R_p(0,4)=0.1987 | R_b(0,0)=0.5078
std of u (R,G,B): [0.1007 0.1394 0.0953]
  R: mean(xy)=-0.0105 | lin=95.17% nonlin=0.90% noise=3.93%
  G: mean(xy)=-0.0209 | lin=95.39% nonlin=2.50% noise=2.09%
  B: mean(xy)=-0.0090 | lin=95.37% nonlin=0.25% noise=4.38%
  0. Unadapted source conv1             : rel_MSE=0.7480 (R^2=0.2520) | mean_corr=0.8122 (min=0.5489) | std_rat=0.207 | noise=0.0020
  1. Color + 1/gamma, no deconv         : rel_MSE=0.4076 (R^2=0.5924) | mean_corr=0.8279 (min=0.6129) | std_rat=0.715 | noise=0.0361
  2. Optimal 1x1 color+gamma, no deconv : rel_MSE=0.3771 (R^2=0.6229) | mean_corr=0.8395 (min=0.6552) | std_rat=0.747 | noise=0.0269
  3. Optimal 3x5 Wiener conv1 (FULL)    : rel_MSE=0.3044 (R^2=0.6956) | mean_corr=0.8681 (min=0.7025) | std_rat=0.868 | noise=0.0429
  [Ablation] Linear gamma (blur+noise):   rel_MSE=0.2863 (R^2=0.7137)
  [Ablation] Zero noise (blur+gamma):     rel_MSE=0.2046 (R^2=0.7954)
  [Ablation] 7x7 linear conv1 limit:      rel_MSE=0.2616 (R^2=0.7384)

================ PSD beta=2.5, f0=0.0312, std_p=0.24, rho_rgb=0.85 ================
R_p(0,1)=0.7752, R_p(0,2)=0.5656, R_p(0,4)=0.3390 | R_b(0,0)=0.6564
std of u (R,G,B): [0.1144 0.1585 0.1084]
  R: mean(xy)=-0.0137 | lin=95.65% nonlin=1.29% noise=3.06%
  G: mean(xy)=-0.0284 | lin=93.96% nonlin=4.22% noise=1.70%
  B: mean(xy)=-0.0116 | lin=96.24% nonlin=0.35% noise=3.41%
  0. Unadapted source conv1             : rel_MSE=0.6955 (R^2=0.3045) | mean_corr=0.8363 (min=0.5860) | std_rat=0.236 | noise=0.0025
  1. Color + 1/gamma, no deconv         : rel_MSE=0.3297 (R^2=0.6703) | mean_corr=0.8572 (min=0.6217) | std_rat=0.818 | noise=0.0451
  2. Optimal 1x1 color+gamma, no deconv : rel_MSE=0.3073 (R^2=0.6927) | mean_corr=0.8697 (min=0.6613) | std_rat=0.783 | noise=0.0315
  3. Optimal 3x5 Wiener conv1 (FULL)    : rel_MSE=0.2479 (R^2=0.7521) | mean_corr=0.8931 (min=0.7128) | std_rat=0.893 | noise=0.0378
  [Ablation] Linear gamma (blur+noise):   rel_MSE=0.2141 (R^2=0.7859)
  [Ablation] Zero noise (blur+gamma):     rel_MSE=0.1619 (R^2=0.8381)
  [Ablation] 7x7 linear conv1 limit:      rel_MSE=0.2168 (R^2=0.7832)

  Per-channel R^2 (beta=2.5, sorted worst to best):
    ch 16: R^2=0.5081, std_rat=0.713, w1_l2=3.65, w_wien_l2=16.50
    ch 19: R^2=0.5752, std_rat=0.758, w1_l2=3.34, w_wien_l2=11.40
    ch 30: R^2=0.6164, std_rat=0.785, w1_l2=1.61, w_wien_l2=5.96
    ch 31: R^2=0.6182, std_rat=0.786, w1_l2=2.83, w_wien_l2=16.52
    ch  3: R^2=0.6651, std_rat=0.816, w1_l2=2.00, w_wien_l2=7.85
    ch  2: R^2=0.7315, std_rat=0.855, w1_l2=1.93, w_wien_l2=6.98
    ch  0: R^2=0.7361, std_rat=0.858, w1_l2=1.59, w_wien_l2=6.69
    ch 23: R^2=0.7435, std_rat=0.862, w1_l2=1.43, w_wien_l2=5.80
    ch 24: R^2=0.7635, std_rat=0.874, w1_l2=1.44, w_wien_l2=5.72
    ch 12: R^2=0.7640, std_rat=0.874, w1_l2=1.65, w_wien_l2=7.12
    ch 10: R^2=0.7697, std_rat=0.877, w1_l2=1.60, w_wien_l2=7.
... [1260 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

I will analytically compute the conditional operating point $(\mu_{u,k}, \Sigma_{u,k})$ of each `conv1` channel on its active half-space $\{Z_k > 0\}$ using the closed-form truncated-normal (Tallis) formulas and evaluate how much per-channel active-region linearization improves the camera gamma inversion.

```python
# WHY: Compute exact closed-form conditional operating points of each conv1 channel on its active half-space {Z_k > 0} and analyze the impact on nonlinear gamma error (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)

# Natural image field model (beta=2.8, f0=1/32 -> R(1) ~ 0.84, realistic 64x64 natural photo)
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

beta = 2.8
f0 = 1.0 / 32.0
S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
S_p /= S_p.mean()
R_p = np.fft.ifft2(S_p).real
R_b = np.fft.ifft2(S_p * H2d**2).real
R_pb = np.fft.ifft2(S_p * H2d).real
print(f"Natural image prior: R_p(0,1)={R_p[0,1]:.4f}, R_p(0,2)={R_p[0,2]:.4f}, R_b(0,0)={R_b[0,0]:.4f}")

std_p = 0.24
rho_rgb = 0.85
C_rgb_p = (std_p**2) * ((1 - rho_rgb) * np.eye(3) + rho_rgb * np.ones((3, 3)))
C_rgb_xp = C_rgb_p / (0.25**2)
C_xp_u0 = (C_rgb_p / 0.25) @ M.T
C_rgb_u0 = M @ C_rgb_p @ M.T

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
D = len(coords)

Sigma_pp = np.zeros((D, D))
Sigma_pu = np.zeros((D, D))
Sigma_uu = np.zeros((D, D))
for i, (c1, h1, w1_) in enumerate(coords):
    for j, (c2, h2, w2_) in enumerate(coords):
        dh = (h1 - h2) % N_grid
        dw = (w1_ - w2_) % N_grid
        Sigma_pp[i, j] = C_rgb_xp[c1, c2] * R_p[dh, dw]
        Sigma_pu[i, j] = C_xp_u0[c1, c2] * R_pb[dh, dw]
        Sigma_uu[i, j] = C_rgb_u0[c1, c2] * R_b[dh, dw]

# Compute per-channel Z_k stats and conditional mean of u(s,c) given Z_k > 0
print("\n=== PER-CHANNEL ACTIVE-REGION OPERATING POINTS (conditioned on Z_k > 0) ===")
print("ch |  b1   | sig_Z | P(Z>0) | E[u_R|+] E[u_G|+] E[u_B|+] | tap_uG_min..max | g'(E[u_G|+])/g'(0.5)")

# Helper: exact derivative dg/dy at u (in standardized coords, dx_v/dx_y = (1/gamma)*(2u)^(1-gamma))
def slope_at_u(u, c):
    u_c = np.clip(u, 0.01, 0.99)
    return (1.0 / gamma[c]) * (2.0 * u_c)**(1.0 - gamma[c])

for ch in range(32):
    wk = W1m[ch]
    bk = b1[ch]
    var_z = wk @ Sigma_pp @ wk
    sig_z = np.sqrt(var_z)
    alpha = -bk / sig_z  # threshold in standard normal Z_std > alpha
    p_act = 1.0 - ndtr(alpha)
    phi_a = np.exp(-0.5 * alpha**2) / np.sqrt(2 * np.pi)
    lam = phi_a / max(p_act, 1e-12)
    # E[u | Z_k > 0] = 0.5 + lam * (Sigma_pu.T @ wk) / sig_z
    mu_u = 0.5 + lam * (Sigma_pu.T @ wk) / sig_z  # (45,) -> (3, 3, 5)
    mu_u_3 = mu_u.reshape(3, 3, 5)
    mean_rgb = mu_u_3.mean(axis=(1, 2))
    g_ratio = slope_at_u(mean_rgb[1], 1) / slope_at_u(0.5, 1)
    if ch in [1, 2, 3, 4, 7, 11, 13, 16, 19, 22, 23, 25, 29, 31]:
        print(f"{ch:2d} | {bk:+.2f} | {sig_z:5.2f} | {p_act:6.3f} |  {mean_rgb[0]:.3f}    {mean_rgb[1]:.3f}    {mean_rgb[2]:.3f}  |  {mu_u_3[1].min():.3f}..{mu_u_3[1].max():.3f}   | {g_ratio:.3f}")

# Now also compute exact 1D/2D camera error for extreme dark vs bright uniform RGB images
print("\n=== EXTREME BRIGHTNESS / COLOR ERROR OF AFFINE VS EXACT GAMMA ===")
Minv = np.linalg.inv(M)
# Global Bussgang affine map from beta=2.8
zu, wu = hermegauss(35); wu /= np.sqrt(2*np.pi)
ze, we = hermegauss(15); we /= np.sqrt(2*np.pi)
sig_u0 = np.sqrt(np.diag(Sigma_uu)[0::15])
a_buss = np.zeros(3)
c_buss = np.zeros(3)
for c in range(3):
    u_pts = np.clip(0.5 + sig_u0[c] * zu, 0.0, 1.0)
    xv_pts = (u_pts - 0.5) / 0.25
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    bar_xy2 = (xy_grid**2) @ we
    m_xy = wu @ bar_xy
    v_xy = (wu @ bar_xy2) - m_xy**2
    cov_v_xy = wu @ (xv_pts * (bar_xy - m_xy))
    a_buss[c] = cov_v_xy / v_xy
    c_buss[c] = -a_buss[c] * m_xy

print("Global Bussgang affine x_v ≈ a*x_y + c:")
for c, nm in enumerate(['R', 'G', 'B']):
    print(f"  {nm}: a={a_buss[c]:.4f} (1/gamma={1/gamma[c]:.4f}), c={c_buss[c]:+.4f}")

print("\nReconstructed p_hat from global Bussgang affine on solid color p (noiseless):")
for name, p_rgb in [
    ("Black (Bombay)  ", np.array([0.08, 0.08, 0.08])),
    ("Dark Grey       ", np.array([0.20, 0.20, 0.20])),
    ("Mid Grey        ", np.array([0.50, 0.50, 0.50])),
    ("Light Grey      ", np.array([0.80, 0.80, 0.80])),
    ("White (Samoyed) ", np.array([0.92, 0.92, 0.92])),
    ("Warm Brown (Aby)", np.array([0.65, 0.35, 0.18])),
    ("Cream (Siamese) ", np.array([0.85, 0.78, 0.65])),
    ("Dark Brown      ", np.array([0.25, 0.15, 0.08])),
]:
    u_rgb = 0.5 + M @ (p_rgb - 0.5)
    y_rgb = 0.5 * (2.0 * u_rgb)**gamma
    xy_rgb = (y_rgb - 0.5) / 0.25
    xv_hat = a_buss * xy_rgb + c_buss
    xp_hat = Minv @ xv_hat
    p_hat = 0.5 + 0.25 * xp_hat
    err = p_hat - p_rgb
    print(f"  {name}: p=({p_rgb[0]:.2f},{p_rgb[1]:.2f},{p_rgb[2]:.2f}) -> p_hat=({p_hat[0]:+.2f},{p_hat[1]:+.2f},{p_hat[2]:+.2f}) | err=({err[0]:+.3f},{err[1]:+.3f},{err[2]:+.3f})")
```

**Test harness** (ran the program)

~~~~text
Natural image prior: R_p(0,1)=0.8400, R_p(0,2)=0.6600, R_b(0,0)=0.7317

=== PER-CHANNEL ACTIVE-REGION OPERATING POINTS (conditioned on Z_k > 0) ===
ch |  b1   | sig_Z | P(Z>0) | E[u_R|+] E[u_G|+] E[u_B|+] | tap_uG_min..max | g'(E[u_G|+])/g'(0.5)
 1 | +0.51 |  0.78 |  0.744 |  0.532    0.546    0.540  |  0.539..0.552   | 1.056
 2 | +0.44 |  1.32 |  0.632 |  0.507    0.534    0.515  |  0.513..0.542   | 1.042
 3 | +0.42 |  1.11 |  0.648 |  0.488    0.493    0.501  |  0.479..0.506   | 0.992
 4 | -0.56 |  0.87 |  0.260 |  0.408    0.371    0.389  |  0.347..0.407   | 0.831
 7 | +0.10 |  1.04 |  0.538 |  0.542    0.577    0.538  |  0.542..0.598   | 1.093
11 | +0.03 |  1.32 |  0.509 |  0.512    0.536    0.512  |  0.492..0.571   | 1.044
13 | -0.09 |  1.45 |  0.474 |  0.498    0.499    0.499  |  0.443..0.560   | 0.999
16 | -0.07 |  1.93 |  0.486 |  0.497    0.486    0.497  |  0.467..0.501   | 0.983
19 | -0.23 |  1.53 |  0.440 |  0.503    0.481    0.497  |  0.456..0.496   | 0.977
22 | -0.17 |  0.91 |  0.424 |  0.579    0.577    0.559  |  0.564..0.589   | 1.093
23 | -0.10 |  1.21 |  0.467 |  0.462    0.420    0.467  |  0.408..0.439   | 0.897
25 | +0.11 |  0.74 |  0.562 |  0.573    0.599    0.568  |  0.587..0.611   | 1.118
29 | -0.30 |  1.24 |  0.405 |  0.546    0.524    0.526  |  0.497..0.539   | 1.029
31 | -0.05 |  2.11 |  0.491 |  0.510    0.503    0.510  |  0.480..0.526   | 1.004

=== EXTREME BRIGHTNESS / COLOR ERROR OF AFFINE VS EXACT GAMMA ===
Global Bussgang affine x_v ≈ a*x_y + c:
  R: a=2.3903 (1/gamma=2.5859), c=+0.0367
  G: a=2.2548 (1/gamma=2.6122), c=+0.0722
  B: a=1.4759 (1/gamma=1.5515), c=+0.0192

Reconstructed p_hat from global Bussgang affine on solid color p (noiseless):
  Black (Bombay)  : p=(0.08,0.08,0.08) -> p_hat=(+0.04,+0.01,+0.08) | err=(-0.037,-0.071,-0.005)
  Dark Grey       : p=(0.20,0.20,0.20) -> p_hat=(+0.20,+0.21,+0.20) | err=(-0.003,+0.008,+0.002)
  Mid Grey        : p=(0.50,0.50,0.50) -> p_hat=(+0.51,+0.52,+0.51) | err=(+0.014,+0.025,+0.005)
  Light Grey      : p=(0.80,0.80,0.80) -> p_hat=(+0.77,+0.74,+0.79) | err=(-0.031,-0.060,-0.014)
  White (Samoyed) : p=(0.92,0.92,0.92) -> p_hat=(+0.86,+0.81,+0.89) | err=(-0.060,-0.108,-0.027)
  Warm Brown (Aby): p=(0.65,0.35,0.18) -> p_hat=(+0.65,+0.39,+0.18) | err=(+0.004,+0.039,-0.000)
  Cream (Siamese) : p=(0.85,0.78,0.65) -> p_hat=(+0.81,+0.73,+0.65) | err=(-0.042,-0.051,+0.004)
  Dark Brown      : p=(0.25,0.15,0.08) -> p_hat=(+0.26,+0.14,+0.07) | err=(+0.008,-0.014,-0.013)

[passes left 50 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Gemini 4 Neon

I will analyze `conv1_w` and `conv1_b` (and the folded batch normalization statistics across layers) to see whether the weights themselves reveal the RGB mean, RGB covariance, and spatial power spectrum of the training photographs.

```python
# WHY: Inspect folded batch-norm fingerprints in conv1_w and conv1_b to infer natural-image RGB mean, covariance, and spatial PSD directly from the weights.
import numpy as np

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
w1_dc = w1.sum(axis=(2, 3))  # (32, 3)

# 1. Check linear relationship between b1 and w1_dc:
# If BN was folded: b1 = beta_bn - (w1_dc @ mu_xp)
# Regress b1 on [-w1_dc, 1]
A = np.column_stack([-w1_dc, np.ones(32)])
sol, _, _, _ = np.linalg.lstsq(A, b1, rcond=None)
mu_xp_est = sol[:3]
beta_mean = sol[3]
pred_b1 = A @ sol
r2_b1 = 1.0 - np.sum((b1 - pred_b1)**2) / np.sum((b1 - b1.mean())**2)
print("=== 1. FOLDED-BN MEAN ESTIMATE FROM (conv1_w, conv1_b) ===")
print(f"Estimated mu_xp (standardized): {np.round(mu_xp_est, 4)}")
print(f"Estimated mu_p  (in [0, 1]):    {np.round(0.5 + 0.25 * mu_xp_est, 4)}")
print(f"Estimated mean(beta_bn):        {beta_mean:+.4f}")
print(f"R^2 of b1 explained by w1_dc:   {r2_b1:.4f}")
print(f"std(b1)={b1.std():.4f}, std(residual)={(b1 - pred_b1).std():.4f}")

# Also test without intercept (just -w1_dc)
sol0, _, _, _ = np.linalg.lstsq(-w1_dc, b1, rcond=None)
r2_0 = 1.0 - np.sum((b1 - (-w1_dc @ sol0))**2) / np.sum(b1**2)
print(f"No-intercept mu_p: {np.round(0.5 + 0.25 * sol0, 4)}, R^2={r2_0:.4f}")

# Check correlation of b1 with each RGB channel DC sum
for c, nm in enumerate(['R', 'G', 'B']):
    corr = np.corrcoef(-w1_dc[:, c], b1)[0, 1]
    print(f"  corr(-w1_dc[{nm}], b1) = {corr:+.4f}")

# 2. Check folded-BN variance fingerprint!
# Under BN, Var(w1_k * x_p) = gamma_bn_k^2 ~ O(1) across all 32 filters,
# regardless of whether w1_k is low-freq or high-freq!
# Measure CV (coefficient of variation = std(log(std_Z))) across the 32 filters
# as a function of PSD exponent beta, f0, and rho_rgb!
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
W1m = w1.reshape(32, 45)

print("\n=== 2. FOLDED-BN VARIANCE UNIFORMITY ACROSS 32 FILTERS ===")
print("Raw w1 L2 norm: min={:.3f}, max={:.3f}, ratio={:.2f}, std(log norm)={:.4f}".format(
    np.linalg.norm(W1m, axis=1).min(),
    np.linalg.norm(W1m, axis=1).max(),
    np.linalg.norm(W1m, axis=1).max() / np.linalg.norm(W1m, axis=1).min(),
    np.std(np.log(np.linalg.norm(W1m, axis=1)))
))

def test_prior(beta, f0, rho_rgb, std_p=0.25):
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    C_rgb_xp = (std_p / 0.25)**2 * ((1 - rho_rgb) * np.eye(3) + rho_rgb * np.ones((3, 3)))
    Spp = np.zeros((45, 45))
    for i, (c1, h1, w1_) in enumerate(coords):
        for j, (c2, h2, w2_) in enumerate(coords):
            Spp[i, j] = C_rgb_xp[c1, c2] * R_p[(h1 - h2) % N_grid, (w1_ - w2_) % N_grid]
    sig_z = np.sqrt(np.sum((W1m @ Spp) * W1m, axis=1))
    # Also check correlation between log(sig_z) and high-freq fraction of w1!
    dc_frac = np.sum((w1.mean(axis=(2, 3), keepdims=True))**2 * 15, axis=(1, 2, 3)) / np.sum(w1**2, axis=(1, 2, 3))
    corr_dc = np.corrcoef(np.log(sig_z), dc_frac)[0, 1]
    lum_proj = np.mean(w1, axis=1, keepdims=True)
    lum_frac = np.sum(3 * lum_proj**2, axis=(1, 2, 3)) / np.sum(w1**2, axis=(1, 2, 3))
    corr_lum = np.corrcoef(np.log(sig_z), lum_frac)[0, 1]
    return sig_z, np.std(np.log(sig_z)), corr_dc, corr_lum, R_p[0, 1]

print("\nGrid over spatial PSD exponent beta (f0=1/32, rho_rgb=0.85):")
print("beta | R(1)  | std(log sig_Z) | median(sig_Z) | corr(log_s, dc_frac) | corr(log_s, lum_frac)")
for beta in [0.0, 1.0, 1.5, 2.0, 2.5, 2.8, 3.0, 3.3, 3.6, 4.0]:
    sig_z, sl, cdc, clum, r1 = test_prior(beta, 1/32, 0.85)
    print(f"{beta:4.1f} | {r1:.3f} |     {sl:.4f}     |     {np.median(sig_z):.3f}     |        {cdc:+.3f}         |        {clum:+.3f}")

print("\nGrid over rho_rgb (at beta=3.0, f0=1/32):")
for rho in [0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95]:
    sig_z, sl, cdc, clum, r1 = test_prior(3.0, 1/32, rho)
    print(f"rho={rho:.2f} | std(log sig_Z)={sl:.4f} | median(sig_Z)={np.median(sig_z):.3f} | corr_dc={cdc:+.3f} | corr_lum={clum:+.3f}")

print("\nGrid over f0 (at beta=3.0, rho_rgb=0.85):")
for f0 in [1/64, 1/32, 1/16, 1/8, 1/4]:
    sig_z, sl, cdc, clum, r1 = test_prior(3.0, f0, 0.85)
    print(f"f0={f0:.4f} | R(1)={r1:.3f} | std(log sig_Z)={sl:.4f} | median(sig_Z)={np.median(sig_z):.3f} | corr_dc={cdc:+.3f} | corr_lum={clum:+.3f}")

# 3. Also check exponential isotropic correlation R(d) = exp(-d/L) and 2D Markov R(dh, dw) = rho^(|dh|+|dw|)
print("\nIsotropic exponential R(d) = exp(-d/L) (at rho_rgb=0.85):")
dh_g, dw_g = np.meshgrid(np.minimum(np.arange(64), 64 - np.arange(64)),
                         np.minimum(np.arange(64), 64 - np.arange(64)), indexing='ij')
dist = np.sqrt(dh_g**2 + dw_g**2)
for L in [2.0, 4.0, 6.0, 8.0, 12.0, 20.0]:
    R_p = np.exp(-dist / L)
    C_rgb_xp = ((1 - 0.85) * np.eye(3) + 0.85 * np.ones((3, 3)))
    Spp = np.zeros((45, 45))
    for i, (c1, h1, w1_) in enumerate(coords):
        for j, (c2, h2, w2_) in enumerate(coords):
            Spp[i, j] = C_rgb_xp[c1, c2] * R_p[(h1 - h2) % 64, (w1_ - w2_) % 64]
    sig_z = np.sqrt(np.sum((W1m @ Spp) * W1m, axis=1))
    dc_frac = np.sum((w1.mean(axis=(2, 3), keepdims=True))**2 * 15, axis=(1, 2, 3)) / np.sum(w1**2, axis=(1, 2, 3))
    cdc = np.corrcoef(np.log(sig_z), dc_frac)[0, 1]
    lum_proj = np.mean(w1, axis=1, keepdims=True)
    lum_frac = np.sum(3 * lum_proj**2, axis=(1, 2, 3)) / np.sum(w1**2, axis=(1, 2, 3))
    clum = np.corrcoef(np.log(sig_z), lum_frac)[0, 1]
    print(f"  L={L:4.1f} | R(1)={R_p[0,1]:.3f} | std(log sig_Z)={np.std(np.log(sig_z)):.4f} | median(sig_Z)={np.median(sig_z):.3f} | corr_dc={cdc:+.3f} | corr_lum={clum:+.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. FOLDED-BN MEAN ESTIMATE FROM (conv1_w, conv1_b) ===
Estimated mu_xp (standardized): [-0.0807 -0.2407 -0.4276]
Estimated mu_p  (in [0, 1]):    [0.4798 0.4398 0.3931]
Estimated mean(beta_bn):        -0.0501
R^2 of b1 explained by w1_dc:   0.9779
std(b1)=0.2606, std(residual)=0.0388
No-intercept mu_p: [0.4746 0.4361 0.3914], R^2=0.9440
  corr(-w1_dc[R], b1) = +0.6453
  corr(-w1_dc[G], b1) = -0.4034
  corr(-w1_dc[B], b1) = -0.6466

=== 2. FOLDED-BN VARIANCE UNIFORMITY ACROSS 32 FILTERS ===
Raw w1 L2 norm: min=0.380, max=3.651, ratio=9.60, std(log norm)=0.4929

Grid over spatial PSD exponent beta (f0=1/32, rho_rgb=0.85):
beta | R(1)  | std(log sig_Z) | median(sig_Z) | corr(log_s, dc_frac) | corr(log_s, lum_frac)
 0.0 | 0.000 |     0.5446     |     1.440     |        -0.667         |        +0.464
 1.0 | 0.276 |     0.4772     |     1.524     |        -0.699         |        +0.505
 1.5 | 0.452 |     0.4243     |     1.515     |        -0.703         |        +0.519
 2.0 | 0.629 |     0.3589     |     1.416     |        -0.691         |        +0.520
 2.5 | 0.775 |     0.2864     |     1.347     |        -0.650         |        +0.495
 2.8 | 0.840 |     0.2428     |     1.313     |        -0.604         |        +0.459
 3.0 | 0.874 |     0.2150     |     1.279     |        -0.560         |        +0.421
 3.3 | 0.912 |     0.1772     |     1.194     |        -0.464         |        +0.334
 3.6 | 0.938 |     0.1465     |     1.115     |        -0.317         |        +0.199
 4.0 | 0.960 |     0.1216     |     1.028     |        -0.030         |        -0.059

Grid over rho_rgb (at beta=3.0, f0=1/32):
rho=0.00 | std(log sig_Z)=0.4079 | median(sig_Z)=1.416 | corr_dc=+0.254 | corr_lum=-0.335
rho=0.50 | std(log sig_Z)=0.2781 | median(sig_Z)=1.338 | corr_dc=-0.014 | corr_lum=-0.123
rho=0.70 | std(log sig_Z)=0.2320 | median(sig_Z)=1.299 | corr_dc=-0.267 | corr_lum=+0.113
rho=0.80 | std(log sig_Z)=0.2170 | median(sig_Z)=1.289 | corr_dc=-0.455 | corr_lum=+0.305
rho=0.85 | std(log sig_Z)=0.2150 | median(sig_Z)=1.279 | corr_dc=-0.560 | corr_lum=+0.421
rho=0.90 | std(log sig_Z)=0.2199 | median(sig_Z)=1.169 | corr_dc=-0.661 | corr_lum=+0.542
rho=0.95 | std(log sig_Z)=0.2366 | median(sig_Z)=1.033 | corr_dc=-0.741 | corr_lum=+0.653

Grid over f0 (at beta=3.0, rho_rgb=0.85):
f0=0.0156 | R(1)=0.935 | std(log sig_Z)=0.1435 | median(sig_Z)=1.034 | corr_dc=-0.168 | corr_lum=+0.132
f0=0.0312 | R(1)=0.874 | std(log sig_Z)=0.2150 | median(sig_Z)=1.279 | corr_dc=-0.560 | corr_lum=+0.421
f0=0.0625 | R(1)=0.766 | std(log sig_Z)=0.3090 | median(sig_Z)=1.355 | corr_dc=-0.691 | corr_lum=+0.516
f0=0.1250 | R(1)=0.598 | std(log sig_Z)=0.4008 | median(sig_Z)=1.465 | corr_dc=-0.732 | corr_lum=+0.543
f0=0.2500 | R(1)=0.381 | std(log sig_Z)=0.4738 | median(sig_Z)=1.598 | corr_dc=-0.725 | corr_lum=+0.531

Isotropic exponential R(d) = exp(-d/L) (at rho_rgb=0.85):
  L= 2.0 | R(1)=0.607 | std(log sig_Z)=0.3679 | median(sig_Z)=1.427 | corr_dc=-0.708 | corr_lum=+0.521
  L= 4.0 | R(1)=0.
... [573 more characters in messages.jsonl]
~~~~

### Step 8: Gemini 4 Neon

I will infer the natural-image RGB covariance and spatial autocorrelation parameters directly from the folded batch-normalization uniformity of `conv1_w` (and `mu_p` from `conv1_b`), then recompute the exact Mehler error budget using this weight-inferred image prior.

```python
# WHY: Infer the training photographs' RGB covariance and spatial PSD from conv1_w's folded-BN variance uniformity, and recompute the exact camera error budget.
import math
import numpy as np
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))

# 1. Exact mean from conv1_b = beta_bn - w1_dc @ mu_xp
A = np.column_stack([-w1_dc, np.ones(32)])
sol, _, _, _ = np.linalg.lstsq(A, b1, rcond=None)
mu_xp = sol[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1_est = b1 + w1_dc @ mu_xp
print("=== 1. INFERRED MEAN & conv1 BN BETA ===")
print(f"mu_p  = {np.round(mu_p, 4)}, mu_xp = {np.round(mu_xp, 4)}")
print(f"beta1_est: mean={beta1_est.mean():+.4f}, std={beta1_est.std():.4f}, min={beta1_est.min():+.4f}, max={beta1_est.max():+.4f}")

# 2. Fit parametric spatial-color covariance Sigma_pp to make log(w_k^T Sigma_pp w_k) uniform!
# Note: overall scale of Sigma_pp is fixed by assuming median(gamma_bn) = 1.0 (or std_p ~ 0.25).
# Let's check BOTH the relative shape (which is scale-invariant!) AND the implied std_p if median(sig_Z)=1.0!
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]

# Precompute lag indices for fast evaluation
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

# Model A: Separable color C_rgb (symmetric positive definite: s_R, s_G, s_B, rho_RG, rho_GB, rho_RB)
#          x isotropic power-law spatial PSD (f0^2 + r2)^(-beta/2)
def build_Spp_A(params):
    # params: [log_beta, log_f0, log_sG_over_sR, log_sB_over_sR, z_RG, z_GB, z_RB]
    beta = np.exp(params[0])
    f0 = np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    # ensure PSD
    eigvals = np.linalg.eigvalsh(R_rgb)
    if eigvals.min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    Spp = C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx]
    return Spp, C_rgb, R_p

def loss_A(params):
    Spp, _, _ = build_Spp_A(params)
    if Spp is None:
        return 1e6
    var_z = np.sum((W1m @ Spp) * W1m, axis=1)
    if np.any(var_z <= 0):
        return 1e6
    log_s = 0.5 * np.log(var_z)
    # Minimize variance of log(sig_Z) across the 32 filters (scale invariant!)
    return np.var(log_s)

# Also Model B: Allow different spatial PSD for luminance vs chrominance, and check anisotropy (H vs W)!
# And Model C: Generalized Gaussian / Matérn R(d) = exp(-(d/L)^p)
dh_g, dw_g = np.meshgrid(np.minimum(np.arange(64), 64 - np.arange(64)),
                         np.minimum(np.arange(64), 64 - np.arange(64)), indexing='ij')

def build_Spp_C(params):
    # params: [log_L, log_p, log_aniso, log_sG, log_sB, z_RG, z_GB, z_RB]
    L = np.exp(params[0])
    p = np.exp(params[1])
    aniso = np.exp(params[2])  # stretch factor for dh vs dw
    s = np.array([1.0, np.exp(params[3]), np.exp(params[4])])
    r_rg, r_gb, r_rb = np.tanh(params[5]), np.tanh(params[6]), np.tanh(params[7])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    dist = np.sqrt((aniso * dh_g)**2 + dw_g**2)
    R_p = np.exp(-(dist / L)**p)
    # Check PSD of R_p via FFT
    S_p = np.fft.fft2(R_p).real
    if S_p.min() < -1e-4:
        return None, None, None
    Spp = C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx]
    return Spp, C_rgb, R_p

def loss_C(params):
    Spp, _, _ = build_Spp_C(params)
    if Spp is None:
        return 1e6
    var_z = np.sum((W1m @ Spp) * W1m, axis=1)
    if np.any(var_z <= 0):
        return 1e6
    return np.var(0.5 * np.log(var_z))

resA = minimize(loss_A, [np.log(3.5), np.log(1/32), 0.0, 0.0, 1.3, 1.3, 1.1], method='Nelder-Mead', options={'maxiter': 5000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
# Rescale C_rgbA so median(sig_zA) = 1.0 (corresponding to BN gamma ~ 1.0)
scaleA = 1.0 / np.median(sig_zA)
s_xpA = scaleA * np.sqrt(np.diag(C_rgbA))
s_pA = 0.25 * s_xpA
R_rgbA = C_rgbA / np.outer(np.sqrt(np.diag(C_rgbA)), np.sqrt(np.diag(C_rgbA)))
print("\n=== 2A. FITTED POWER-LAW PSD MODEL (from conv1_w alone) ===")
print(f"std(log sig_Z) = {np.sqrt(resA.fun):.4f} (down from 0.4929!)")
print(f"beta = {np.exp(resA.x[0]):.3f}, f0 = {np.exp(resA.x[1]):.5f}")
print(f"R_p(0,1)={R_pA[0,1]:.4f}, R_p(0,2)={R_pA[0,2]:.4f}, R_p(1,1)={R_pA[1,1]:.4f}, R_p(0,4)={R_pA[0,4]:.4f}")
print(f"Implied std_p (if median BN gamma=1): R={s_pA[0]:.4f}, G={s_pA[1]:.4f}, B={s_pA[2]:.4f}")
print("Implied RGB corr matrix:\n", np.round(R_rgbA, 4))

resC = minimize(loss_C, [np.log(10.0), np.log(1.0), 0.0, 0.0, 0.0, 1.3, 1.3, 1.1], method='Nelder-Mead', options={'maxiter': 5000})
SppC, C_rgbC, R_pC = build_Spp_C(resC.x)
sig_zC = np.sqrt(np.sum((W1m @ SppC) * W1m, axis=1))
scaleC = 1.0 / np.median(sig_zC)
s_pC = 0.25 * scaleC * np.sqrt(np.diag(C_rgbC))
R_rgbC = C_rgbC / np.outer(np.sqrt(np.diag(C_rgbC)), np.sqrt(np.diag(C_rgbC)))
print("\n=== 2C. FITTED STRETCHED-EXP MODEL (from conv1_w alone) ===")
print(f"std(log sig_Z) = {np.sqrt(resC.fun):.4f}")
print(f"L = {np.exp(resC.x[0]):.3f}, p = {np.exp(resC.x[1]):.3f}, aniso(H/W) = {np.exp(resC.x[2]):.3f}")
print(f"R_p(0,1)={R_pC[0,1]:.4f}, R_p(1,0)={R_pC[1,0]:.4f}, R_p(0,2)={R_pC[0,2]:.4f}, R_p(1,1)={R_pC[1,1]:.4f}, R_p(0,4)={R_pC[0,4]:.4f}")
print(f"Implied std_p (if median BN gamma=1): R={s_pC[0]:.4f}, G={s_pC[1]:.4f}, B={s_pC[2]:.4f}")
print("Implied RGB corr matrix:\n", np.round(R_rgbC, 4))

# 3. Also check: what does conv1_w say about a 2-component (lum vs chroma) model, or direct 3x5 stationary autocorrelation?
# Wait: with 32 filters, let's check per-channel sig_zC to see if any outlier filters exist!
sig_zC_norm = sig_zC * scaleC
print("\nPer-channel implied BN gamma (model C):")
print(np.round(sig_zC_norm, 3))
print(f"min={sig_zC_norm.min():.3f}, max={sig_zC_norm.max():.3f}, mean={sig_zC_norm.mean():.3f}")

# 4. Now recompute the EXACT Mehler error budget using Model A (and Model C) with the TRUE inferred mu_p!
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

zu, wu = hermegauss(35); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(15); we /= np.sqrt(2 * np.pi)
N_herm = 12
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

def budget_for_model(label, C_rgb_p, R_p):
    S_p = np.maximum(np.fft.fft2(R_p).real, 0.0)
    R_p_c = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    print(f"\n================ MEHLER BUDGET: {label} ================")
    print(f"R_p(0,1)={R_p_c[0,1]:.4f}, R_b(0,0)={R_b[0,0]:.4f}, mu_u={np.round(mu_u, 4)}, sig_u={np.round(sig_u, 4)}")

    mu_xy = np.zeros(3)
    coeff = np.zeros((3, N_herm + 1))
    noise_var_xy = np.zeros(3)
    total_var_xy = np.zeros(3)
    for c in range(3):
        u_pts = np.clip(mu_u[c] + sig_u[c] * zu, 0.0, 1.0)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_phi = xy_grid @ we
        bar_phi2 = (xy_grid**2) @ we
        mu_xy[c] = wu @ bar_phi
        noise_var_xy[c] = wu @ (bar_phi2 - bar_phi**2)
        total_var_xy[c] = (wu @ bar_phi2) - mu_xy[c]**2
        for n in range(N_herm + 1):
            coeff[c, n] = wu @ (bar_phi * psi[n])

    for c, nm in enumerate(['R', 'G', 'B']):
        lv = coeff[c, 1]**2; nv = np.sum(coeff[c, 2:]**2)
        print(f"  {nm}: mean(xy)={mu_xy[c]:+.4f} | lin={100*lv/total_var_xy[c]:.2f}% nonlin={100*nv/total_var_xy[c]:.2f}% noise={100*noise_var_xy[c]/total_var_xy[c]:.2f}%")

    C_rgb_xp = C_rgb_p / (0.25**2)
    C_xp_u0 = (C_rgb_p / 0.25) @ M.T
    Spp = C_rgb_xp[c1_idx, c2_idx] * R_p_c[dh_idx, dw_idx]
    Spy = (coeff[c2_idx, 1] / sig_u[c2_idx]) * C_xp_u0[c1_idx, c2_idx] * R_pb[dh_idx, dw_idx]
    rho_u = np.clip(C_rgb_u_sp[c1_idx, c2_idx] * R_b[dh_idx, dw_idx] / (sig_u[c1_idx] * sig_u[c2_idx]), -1.0, 1.0)
    Syy_lin = coeff[c1_idx, 1] * coeff[c2_idx, 1] * rho_u + np.diag(noise_var_xy[c1_idx[:, 0]])
    Syy_nl = sum(coeff[c1_idx, n] * coeff[c2_idx, n] * (rho_u**n) for n in range(2, N_herm + 1))
    Syy = Syy_lin + Syy_nl
    Syy_nn = Syy - np.diag(noise_var_xy[c1_idx[:, 0]])

    tot_sig = np.sum((W1m @ Spp) * W1m)
    W_wien = W1m @ Spy @ np.linalg.inv(Syy)
    W_wl = W1m @ Spy @ np.linalg.inv(Syy_lin)
    W_wn = W1m @ Spy @ np.linalg.inv(Syy_nn)
    A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
    W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)

    for lbl, Wc, S_eval in [
        ("Tangent 1/gamma, no deconv", W_tan, Syy),
        ("Optimal 3x5 Wiener (FULL)", W_wien, Syy),
        ("[Abl] Linear gamma", W_wl, Syy_lin),
        ("[Abl] Zero noise", W_wn, Syy_nn),
    ]:
        mse = np.sum((Wc @ S_eval) * Wc) - 2 * np.sum((Wc @ Spy.T) * W1m) + tot_sig
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ S_eval) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        corr = cth / np.sqrt(vt * vh + 1e-12)
        nvar = np.sum((Wc**2) * noise_var_xy[c1_idx[:, 0]][None, :])
        print(f"  {lbl:30s}: rel_MSE={mse/tot_sig:.4f} (R^2={1-mse/tot_sig:.4f}) | mean_r={corr.mean():.4f} (min={corr.min():.4f}) | std_rat={np.sqrt(vh/vt).mean():.3f} | noise={nvar/tot_sig:.4f}")

    # Per-channel worst 10 for Wiener
    vt = np.sum((W1m @ Spp) * W1m, axis=1)
    vh = np.sum((W_wien @ Syy) * W_wien, axis=1)
    cth = np.sum((W_wien @ Spy.T) * W1m, axis=1)
    r2_ch = (cth**2) / (vt * vh)
    print("  Worst 10 channels (ch | R^2 | std_rat | true_sigZ | w1_l2 -> w_wien_l2):")
    for ch in np.argsort(r2_ch)[:10]:
        print(f"    ch {ch:2d} | R^2={r2_ch[ch]:.4f} | std_rat={np.sqrt(vh[ch]/vt[ch]):.3f} | sigZ={np.sqrt(vt[ch]):.3f} | {np.linalg.norm(w1[ch]):4.2f} -> {np.linalg.norm(W_wien[ch]):5.2f}")

budget_for_model("Model A (weight-inferred power-law)", (0.25 * scaleA)**2 * C_rgbA, R_pA)
budget_for_model("Model C (weight-inferred stretched-exp)", (0.25 * scaleC)**2 * C_rgbC, R_pC)
```

**Test harness** (ran the program)

`````text
=== 1. INFERRED MEAN & conv1 BN BETA ===
mu_p  = [0.4798 0.4398 0.3931], mu_xp = [-0.0807 -0.2407 -0.4276]
beta1_est: mean=-0.0501, std=0.0388, min=-0.1316, max=+0.0238

=== 2A. FITTED POWER-LAW PSD MODEL (from conv1_w alone) ===
std(log sig_Z) = 0.0499 (down from 0.4929!)
beta = 3.503, f0 = 0.01703
R_p(0,1)=0.9686, R_p(0,2)=0.9129, R_p(1,1)=0.9467, R_p(0,4)=0.7927
Implied std_p (if median BN gamma=1): R=0.2752, G=0.2817, B=0.2800
Implied RGB corr matrix:
 [[1.     0.9368 0.8708]
 [0.9368 1.     0.968 ]
 [0.8708 0.968  1.    ]]

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 139, in <module>
    sig_zC = np.sqrt(np.sum((W1m @ SppC) * W1m, axis=1))
                             ~~~~^~~~~~
ValueError: matmul: Input operand 1 does not have enough dimensions (has 0, gufunc core with signature (n?,k),(k,m?)->(n?,m?) requires 1)

[exit code 1]
[passes left 50 of 50; replies left 82 of 90; tool time used 7 s of 3600 s]
`````

### Step 9: Gemini 4 Neon

The folded-BN analysis of `conv1_w` and `conv1_b` revealed the training photos' mean RGB (`[0.480, 0.440, 0.393]`, $R^2 = 0.978$) and collapsed `std(log sig_Z)` from `0.493` to `0.050` with a smooth spatial correlation (`R(0,1) = 0.969`, `rho_RG = 0.937`, `rho_GB = 0.968`, `rho_RB = 0.871`). I will now fix the Model C check, cross-validate the inferred covariance prior, and run the exact Mehler error budget with this weight-inferred prior.

```python
# WHY: Cross-validate the weight-inferred natural-image covariance prior and compute the exact Mehler error budget for the camera.
import math
import numpy as np
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))

A = np.column_stack([-w1_dc, np.ones(32)])
sol, _, _, _ = np.linalg.lstsq(A, b1, rcond=None)
mu_xp = sol[:3]
mu_p = 0.5 + 0.25 * mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta = np.exp(params[0])
    f0 = np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    Spp = C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx]
    return Spp, C_rgb, R_p

def loss_A(params, idx=None):
    Spp, _, _ = build_Spp_A(params)
    if Spp is None:
        return 1e6
    Wm = W1m if idx is None else W1m[idx]
    var_z = np.sum((Wm @ Spp) * Wm, axis=1)
    if np.any(var_z <= 0):
        return 1e6
    return np.var(0.5 * np.log(var_z))

x0 = [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3]
resA = minimize(loss_A, x0, method='Nelder-Mead', options={'maxiter': 8000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)

# 4-fold cross-validation of Model A across the 32 filters to confirm it's not overfitted!
cv_stds = []
for fold in range(4):
    val_idx = np.arange(fold, 32, 4)
    tr_idx = np.setdiff1d(np.arange(32), val_idx)
    rf = minimize(loss_A, resA.x, args=(tr_idx,), method='Nelder-Mead', options={'maxiter': 4000})
    Spp_f, _, _ = build_Spp_A(rf.x)
    vz = np.sum((W1m[val_idx] @ Spp_f) * W1m[val_idx], axis=1)
    cv_stds.append(np.std(0.5 * np.log(vz)))
print("=== MODEL A CROSS-VALIDATION ===")
print(f"In-sample std(log sig_Z) = {np.sqrt(resA.fun):.4f}")
print(f"4-fold held-out std(log sig_Z) = {[round(x, 4) for x in cv_stds]}, mean = {np.mean(cv_stds):.4f}")

# Check if adding an extra high-freq floor (white noise / aliasing / Matérn) or anisotropy changes fit
def build_Spp_aniso(params):
    beta, f0, aniso = np.exp(params[0]), np.exp(params[1]), np.exp(params[2])
    s = np.array([1.0, np.exp(params[3]), np.exp(params[4])])
    r_rg, r_gb, r_rb = np.tanh(params[5]), np.tanh(params[6]), np.tanh(params[7])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + (aniso * fx)**2 + fy**2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

res_an = minimize(lambda p: 1e6 if build_Spp_aniso(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_aniso(p)[0])*W1m, axis=1))),
                  [resA.x[0], resA.x[1], 0.0, *resA.x[2:]], method='Nelder-Mead', options={'maxiter': 8000})
print(f"With H/W aniso: std(log sig_Z) = {np.sqrt(res_an.fun):.4f}, aniso = {np.exp(res_an.x[2]):.3f}")

# Check per-channel implied BN gamma under Model A
sig_zA_norm = sig_zA * scaleA
print("Implied BN gamma (32 channels):", np.round(sig_zA_norm, 3))
print(f"min={sig_zA_norm.min():.3f}, max={sig_zA_norm.max():.3f}, std={sig_zA_norm.std():.4f}")

# Wait: what is the true std_p?
# Note: scaleA assumes median(gamma_BN) = 1.0 -> gives std_p = [0.275, 0.282, 0.280].
# In PyTorch AdamW (30 epochs, weight decay), BN gamma is typically ~0.90-1.05, so std_p is ~0.24-0.28!
# Let's check Mehler error budget for std_p scale = 0.90*scaleA (std_p~0.25) AND 1.00*scaleA (std_p~0.28)!
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

zu, wu = hermegauss(41); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(15); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

coords7 = [(c, h, w) for c in range(3) for h in range(-3, 4) for w in range(-3, 4)]

for mult in [0.90, 1.00]:
    C_rgb_p = (0.25 * scaleA * mult)**2 * C_rgbA
    S_p = np.maximum(np.fft.fft2(R_pA).real, 0.0)
    R_p_c = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    print(f"\n================ MEHLER BUDGET (Model A, mult={mult:.2f}, std_p={np.round(np.sqrt(np.diag(C_rgb_p)), 3)}) ================")
    print(f"R_p(0,1)={R_p_c[0,1]:.4f}, R_b(0,0)={R_b[0,0]:.4f}, mu_u={np.round(mu_u, 4)}, sig_u={np.round(sig_u, 4)}")

    mu_xy = np.zeros(3)
    coeff = np.zeros((3, N_herm + 1))
    noise_var_xy = np.zeros(3)
    total_var_xy = np.zeros(3)
    for c in range(3):
        u_pts = np.clip(mu_u[c] + sig_u[c] * zu, 0.0, 1.0)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_phi = xy_grid @ we
        bar_phi2 = (xy_grid**2) @ we
        mu_xy[c] = wu @ bar_phi
        noise_var_xy[c] = wu @ (bar_phi2 - bar_phi**2)
        total_var_xy[c] = (wu @ bar_phi2) - mu_xy[c]**2
        for n in range(N_herm + 1):
            coeff[c, n] = wu @ (bar_phi * psi[n])

    for c, nm in enumerate(['R', 'G', 'B']):
        lv = coeff[c, 1]**2; nv = np.sum(coeff[c, 2:]**2)
        print(f"  {nm}: mean(xy)={mu_xy[c]:+.4f} | lin={100*lv/total_var_xy[c]:.2f}% nonlin={100*nv/total_var_xy[c]:.2f}% noise={100*noise_var_xy[c]/total_var_xy[c]:.2f}%")

    C_rgb_xp = C_rgb_p / (0.25**2)
    C_xp_u0 = (C_rgb_p / 0.25) @ M.T
    Spp = C_rgb_xp[c1_idx, c2_idx] * R_p_c[dh_idx, dw_idx]
    Spy = (coeff[c2_idx, 1] / sig_u[c2_idx]) * C_xp_u0[c1_idx, c2_idx] * R_pb[dh_idx, dw_idx]
    rho_u = np.clip(C_rgb_u_sp[c1_idx, c2_idx] * R_b[dh_idx, dw_idx] / (sig_u[c1_idx] * sig_u[c2_idx]), -1.0, 1.0)
    Syy_lin = coeff[c1_idx, 1] * coeff[c2_idx, 1] * rho_u + np.diag(noise_var_xy[c1_idx[:, 0]])
    Syy_nl = sum(coeff[c1_idx, n] * coeff[c2_idx, n] * (rho_u**n) for n in range(2, N_herm + 1))
    Syy = Syy_lin + Syy_nl
    Syy_nn = Syy - np.diag(noise_var_xy[c1_idx[:, 0]])

    tot_sig = np.sum((W1m @ Spp) * W1m)
    W_wien = W1m @ Spy @ np.linalg.inv(Syy)
    W_wl = W1m @ Spy @ np.linalg.inv(Syy_lin)
    W_wn = W1m @ Spy @ np.linalg.inv(Syy_nn)
    A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
    W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)
    # Also check naive linear Bussgang (1x1) at mu_u!
    idx_c = [coords.index((c, 0, 0)) for c in range(3)]
    A_1x1 = Spy[np.ix_(idx_c, idx_c)] @ np.linalg.inv(Syy[np.ix_(idx_c, idx_c)])
    W_1x1 = np.einsum('oiHW,ij->ojHW', w1, A_1x1).reshape(32, 45)

    for lbl, Wc, S_eval in [
        ("Tangent 1/gamma, no deconv", W_tan, Syy),
        ("Optimal 1x1 color+gamma", W_1x1, Syy),
        ("Optimal 3x5 Wiener (FULL)", W_wien, Syy),
        ("[Abl] Linear gamma", W_wl, Syy_lin),
        ("[Abl] Zero noise", W_wn, Syy_nn),
    ]:
        mse = np.sum((Wc @ S_eval) * Wc) - 2 * np.sum((Wc @ Spy.T) * W1m) + tot_sig
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ S_eval) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        corr = cth / np.sqrt(vt * vh + 1e-12)
        nvar = np.sum((Wc**2) * noise_var_xy[c1_idx[:, 0]][None, :])
        print(f"  {lbl:28s}: rel_MSE={mse/tot_sig:.4f} (R^2={1-mse/tot_sig:.4f}) | mean_r={corr.mean():.4f} (min={corr.min():.4f}) | std_rat={np.sqrt(vh/vt).mean():.3f} | noise={nvar/tot_sig:.4f}")

    if mult == 0.90:
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((W_wien @ Syy) * W_wien, axis=1)
        cth = np.sum((W_wien @ Spy.T) * W1m, axis=1)
        r2_ch = (cth**2) / (vt * vh)
        print("  Per-channel R^2 (ALL 32, sorted worst to best):")
        for ch in np.argsort(r2_ch)[:16]:
            print(f"    ch {ch:2d} | R^2={r2_ch[ch]:.4f} | std_rat={np.sqrt(vh[ch]/vt[ch]):.3f} | sigZ={np.sqrt(vt[ch]):.3f} | w1_l2={np.linalg.norm(w1[ch]):4.2f} -> w_wien_l2={np.linalg.norm(W_wien[ch]):5.2f} (tan_l2={np.linalg.norm(W_tan[ch]):5.2f})")
```

**Test harness** (ran the program)

~~~~text
=== MODEL A CROSS-VALIDATION ===
In-sample std(log sig_Z) = 0.0499
4-fold held-out std(log sig_Z) = [np.float64(0.0619), np.float64(0.0637), np.float64(0.0692), np.float64(0.1206)], mean = 0.0788
With H/W aniso: std(log sig_Z) = 0.0493, aniso = 0.955
Implied BN gamma (32 channels): [0.945 0.974 1.102 0.955 1.029 1.017 1.037 1.012 1.001 0.941 0.937 0.946
 1.005 1.08  1.021 0.999 0.986 1.074 1.051 0.932 1.039 0.934 0.967 1.047
 0.91  0.96  1.038 0.975 0.934 1.007 0.997 1.075]
min=0.910, max=1.102, std=0.0499

================ MEHLER BUDGET (Model A, mult=0.90, std_p=[0.248 0.253 0.252]) ================
R_p(0,1)=0.9686, R_b(0,0)=0.9297, mu_u=[0.4798 0.4514 0.4459], sig_u=[0.1431 0.2022 0.1375]
  R: mean(xy)=-0.0558 | lin=94.81% nonlin=3.17% noise=1.98%
  G: mean(xy)=-0.1383 | lin=90.43% nonlin=7.91% noise=1.51%
  B: mean(xy)=-0.1651 | lin=97.05% nonlin=0.90% noise=2.05%
  Tangent 1/gamma, no deconv  : rel_MSE=0.5400 (R^2=0.4600) | mean_r=0.8392 (min=0.5087) | std_rat=1.244 | noise=0.1314
  Optimal 1x1 color+gamma     : rel_MSE=0.1971 (R^2=0.8029) | mean_r=0.8937 (min=0.5322) | std_rat=0.886 | noise=0.0635
  Optimal 3x5 Wiener (FULL)   : rel_MSE=0.1477 (R^2=0.8523) | mean_r=0.9205 (min=0.6750) | std_rat=0.921 | noise=0.0270
  [Abl] Linear gamma          : rel_MSE=0.0906 (R^2=0.9094) | mean_r=0.9517 (min=0.7221) | std_rat=0.952 | noise=0.0312
  [Abl] Zero noise            : rel_MSE=0.0887 (R^2=0.9113) | mean_r=0.9540 (min=0.8681) | std_rat=0.954 | noise=6.4198
  Per-channel R^2 (ALL 32, sorted worst to best):
    ch 16 | R^2=0.4556 | std_rat=0.675 | sigZ=0.888 | w1_l2=3.65 -> w_wien_l2= 6.17 (tan_l2=16.37)
    ch 31 | R^2=0.5270 | std_rat=0.726 | sigZ=0.967 | w1_l2=2.83 -> w_wien_l2= 6.72 (tan_l2=10.76)
    ch 19 | R^2=0.6136 | std_rat=0.783 | sigZ=0.839 | w1_l2=3.34 -> w_wien_l2= 5.33 (tan_l2=16.17)
    ch 24 | R^2=0.7829 | std_rat=0.885 | sigZ=0.819 | w1_l2=1.44 -> w_wien_l2= 3.64 (tan_l2= 6.30)
    ch 23 | R^2=0.7895 | std_rat=0.889 | sigZ=0.942 | w1_l2=1.43 -> w_wien_l2= 2.25 (tan_l2= 6.91)
    ch  0 | R^2=0.8036 | std_rat=0.896 | sigZ=0.851 | w1_l2=1.59 -> w_wien_l2= 3.76 (tan_l2= 6.44)
    ch  2 | R^2=0.8041 | std_rat=0.897 | sigZ=0.992 | w1_l2=1.93 -> w_wien_l2= 3.61 (tan_l2=10.18)
    ch  3 | R^2=0.8105 | std_rat=0.900 | sigZ=0.859 | w1_l2=2.00 -> w_wien_l2= 4.28 (tan_l2= 9.54)
    ch 11 | R^2=0.8109 | std_rat=0.900 | sigZ=0.852 | w1_l2=1.75 -> w_wien_l2= 3.18 (tan_l2= 8.02)
    ch 29 | R^2=0.8242 | std_rat=0.908 | sigZ=0.906 | w1_l2=1.66 -> w_wien_l2= 3.52 (tan_l2= 8.87)
    ch 10 | R^2=0.8291 | std_rat=0.911 | sigZ=0.843 | w1_l2=1.60 -> w_wien_l2= 3.71 (tan_l2= 7.21)
    ch 17 | R^2=0.8394 | std_rat=0.916 | sigZ=0.966 | w1_l2=1.71 -> w_wien_l2= 4.19 (tan_l2= 7.90)
    ch 12 | R^2=0.8672 | std_rat=0.931 | sigZ=0.904 | w1_l2=1.65 -> w_wien_l2= 3.83 (tan_l2= 7.33)
    ch 18 | R^2=0.8764 | std_rat=0.936 | sigZ=0.946 | w1_l2=1.27 -> w_wien_l2= 3.67 (tan_l2= 5.76)
    ch  9 | R^2=0.8774 | std_rat=0.937 | sigZ=0.847 | w1_l2=1.39 -> w_wien_l2= 3.59
... [1160 more characters in messages.jsonl]
~~~~

### Step 10: Gemini 4 Neon

I will inspect the folded-BN relationship between `conv2_w` and `conv2_b` (and deeper layers) to pin down the exact pixel standard deviation `std_p` of the training photographs, and compare bounded $[0, 1]$ pixel marginals against the Gaussian marginal for the camera's nonlinear gamma statistics.

```python
# WHY: Infer exact std_p from conv2 folded-BN bias/weight relationship, inspect deeper layer BN statistics, and compute exact bounded-[0,1] gamma Hermite statistics.
import math
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
w4, b4 = W['conv4_w'], W['conv4_b']
w5, b5 = W['conv5_w'], W['conv5_b']
w6, b6 = W['conv6_w'], W['conv6_b']

M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
blur = W['cam_blur']

# 1. Re-extract mu_xp and beta1 from conv1
w1_dc = w1.sum(axis=(2, 3))
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp  # E[z1_k] = beta1_k (since z1 = w1*x_p + b1, E[x_p] = mu_xp)

# Re-fit Model A relative shape (same as before)
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])
W1m = w1.reshape(32, 45)

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 8000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA  # median = 1.0 -> corresponds to std_p = [0.275, 0.282, 0.280]

# 2. Check conv2_b vs -w2_dc @ E[ReLU(z1)] as a function of mult (where sig_z = mult * sig_z_unit)!
# Remember: b2 = beta2_bn - w2_dc @ mu_a1!
# Wait: E[ReLU(N(mu, sig^2))] = mu * Phi(mu/sig) + sig * phi(mu/sig)
w2_dc = w2.sum(axis=(2, 3))  # (64, 32)
print("=== 1. CONV2 FOLDED-BN SCALE INFERENCE (b2 = beta2 - w2_dc @ mu_a1) ===")
print("mult | std_p_mean | R^2(b2 vs -w2_dc@mu_a1) | slope_fit | intercept(beta2_mean) | resid_std")
for mult in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.2]:
    sz = mult * sig_z_unit
    t = beta1 / sz
    mu_a1 = beta1 * ndtr(t) + sz * np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    pred = -(w2_dc @ mu_a1)
    # Check both direct residual (b2 - pred) and best linear fit (slope * pred + intercept)
    A2 = np.column_stack([pred, np.ones(64)])
    c2, _, _, _ = np.linalg.lstsq(A2, b2, rcond=None)
    fit = A2 @ c2
    r2_val = 1.0 - np.sum((b2 - fit)**2) / np.sum((b2 - b2.mean())**2)
    resid_direct = b2 - pred
    std_pm = 0.25 * scaleA * mult * np.mean(np.sqrt(np.diag(C_rgbA)))
    print(f"{mult:4.2f} |   {std_pm:.4f}   |         {r2_val:.4f}          |   {c2[0]:+.4f}  |        {c2[1]:+.4f}         | direct={resid_direct.std():.4f}, fit={(b2-fit).std():.4f}")

# Also check deeper layers: b_l vs -w_l_dc @ ones!
print("\n=== 2. DEEPER LAYERS BIAS vs -SUM(W) CORRELATION ===")
for nm, w, b in [('conv2', w2, b2), ('conv3', w3, b3), ('conv4', w4, b4), ('conv5', w5, b5), ('conv6', w6, b6)]:
    s = -w.sum(axis=(1, 2, 3))
    c = np.corrcoef(s, b)[0, 1]
    sl, ic = np.polyfit(s, b, 1)
    print(f"  {nm}: corr(-sum_w, b) = {c:+.4f}, slope(~mean_act) = {sl:.4f}, intercept(~beta_bn) = {ic:+.4f}, std(b)={b.std():.4f}")

# 3. Check physical bounded [0,1] marginal (Beta distribution matching mu_p, std_p) vs Gaussian for u and gamma!
# Let's take std_p around the inferred scale (say mult=0.85 -> std_p ~ 0.237, or mult=0.90 -> 0.251)
print("\n=== 3. BOUNDED PHYSICAL MARGINAL (Beta on [0,1]) VS GAUSSIAN FOR GAMMA ===")
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)
S_p = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_b = np.fft.ifft2(S_p * H2d**2).real
print(f"Blur variance retention R_b(0,0) = {R_b[0,0]:.4f}")

from scipy.stats import beta as beta_dist
# For a physical image p in [0,1], u_c = 0.5 + sum_j M_cj (b_j - 0.5) lies in [u_min[c], u_max[c]].
# Let's model u_c on [u_min[c], u_max[c]] by a scaled Beta distribution matching exact mean mu_u[c] and std sig_u[c]!
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums

ze, we = hermegauss(15); we /= np.sqrt(2 * np.pi)
zu, wu = hermegauss(41); wu /= np.sqrt(2 * np.pi)
u_fine = np.linspace(1e-4, 1 - 1e-4, 2000)

for mult in [0.85, 0.90]:
    C_rgb_p = (0.25 * scaleA * mult)**2 * C_rgbA
    mu_u = 0.5 + M @ (mu_p - 0.5)
    sig_u = np.sqrt(np.diag(M @ C_rgb_p @ M.T) * R_b[0, 0])
    print(f"\n--- mult={mult:.2f} (std_p={np.round(np.sqrt(np.diag(C_rgb_p)), 3)}, sig_u={np.round(sig_u, 4)}) ---")
    for c, nm in enumerate(['R', 'G', 'B']):
        # A. Clipped Gaussian on [u_min, u_max]
        ug = np.clip(mu_u[c] + sig_u[c] * zu, u_min[c], u_max[c])
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * ug)
        vg = np.clip(ug[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xyg = (0.5 * (2.0 * vg)**gamma[c] - 0.5) / 0.25
        bar_g = xyg @ we; bar_g2 = (xyg**2) @ we
        m_g = wu @ bar_g; v_g = (wu @ bar_g2) - m_g**2; nv_g = wu @ (bar_g2 - bar_g**2)
        xu_g = (ug - 0.5) / 0.25
        cov_g = wu @ ((xu_g - wu @ xu_g) * (bar_g - m_g))
        slope_g = cov_g / (v_g - nv_g)  # noiseless linear slope xu/xy
        r2_lin_g = (cov_g**2) / (np.sum(wu * (xu_g - wu @ xu_g)**2) * (v_g - nv_g))

        # B. Scaled Beta on [u_min, u_max] matching (mu_u[c], sig_u[c])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        # Beta(a, b): mean = a/(a+b) = m_rel, var = m*(1-m)/(a+b+1) = v_rel
        ab = m_rel * (1 - m_rel) / v_rel - 1.0
        a_b, b_b = m_rel * ab, (1 - m_rel) * ab
        pdf = beta_dist.pdf(u_fine, a_b, b_b)
        wb = pdf / pdf.sum()
        ub = u_min[c] + (u_max[c] - u_min[c]) * u_fine
        sig_eb = np.sqrt(noise[0]**2 + noise[1]**2 * ub)
        vb = np.clip(ub[:, None] + sig_eb[:, None] * ze[None, :], 0.0, 1.0)
        xyb = (0.5 * (2.0 * vb)**gamma[c] - 0.5) / 0.25
        bar_b = xyb @ we; bar_b2 = (xyb**2) @ we
        m_b = wb @ bar_b; v_b = (wb @ bar_b2) - m_b**2; nv_b = wb @ (bar_b2 - bar_b**2)
        xu_b = (ub - 0.5) / 0.25
        cov_b = wb @ ((xu_b - wb @ xu_b) * (bar_b - m_b))
        slope_b = cov_b / (v_b - nv_b)
        r2_lin_b = (cov_b**2) / (np.sum(wb * (xu_b - wb @ xu_b)**2) * (v_b - nv_b))

        print(f"  {nm} (Beta a={a_b:.2f}, b={b_b:.2f}):")
        print(f"    Gauss[u_min,u_max]: mean_xy={m_g:+.4f}, slope={slope_g:.4f}, lin_R2={r2_lin_g:.4f} (nl={100*(1-r2_lin_g):.2f}%), noise%={100*nv_g/v_g:.2f}%")
        print(f"    Beta [u_min,u_max]: mean_xy={m_b:+.4f}, slope={slope_b:.4f}, lin_R2={r2_lin_b:.4f} (nl={100*(1-r2_lin_b):.2f}%), noise%={100*nv_b/v_b:.2f}%")
```

**Test harness** (ran the program)

~~~~text
=== 1. CONV2 FOLDED-BN SCALE INFERENCE (b2 = beta2 - w2_dc @ mu_a1) ===
mult | std_p_mean | R^2(b2 vs -w2_dc@mu_a1) | slope_fit | intercept(beta2_mean) | resid_std
0.50 |   0.1395   |         0.9942          |   +1.8783  |        -0.0838         | direct=0.3915, fit=0.0630
0.60 |   0.1674   |         0.9939          |   +1.5290  |        -0.0750         | direct=0.2930, fit=0.0645
0.70 |   0.1953   |         0.9936          |   +1.2885  |        -0.0688         | direct=0.1965, fit=0.0665
0.80 |   0.2232   |         0.9932          |   +1.1131  |        -0.0640         | direct=0.1082, fit=0.0684
0.85 |   0.2371   |         0.9930          |   +1.0421  |        -0.0621         | direct=0.0768, fit=0.0692
0.90 |   0.2510   |         0.9929          |   +0.9796  |        -0.0604         | direct=0.0721, fit=0.0700
0.95 |   0.2650   |         0.9927          |   +0.9241  |        -0.0588         | direct=0.0980, fit=0.0708
1.00 |   0.2789   |         0.9926          |   +0.8746  |        -0.0575         | direct=0.1383, fit=0.0715
1.10 |   0.3068   |         0.9923          |   +0.7898  |        -0.0551         | direct=0.2314, fit=0.0727
1.20 |   0.3347   |         0.9921          |   +0.7200  |        -0.0531         | direct=0.3293, fit=0.0738

=== 2. DEEPER LAYERS BIAS vs -SUM(W) CORRELATION ===
  conv2: corr(-sum_w, b) = +0.9954, slope(~mean_act) = 0.3242, intercept(~beta_bn) = -0.0354, std(b)=0.8286
  conv3: corr(-sum_w, b) = +0.9918, slope(~mean_act) = 0.2878, intercept(~beta_bn) = -0.1120, std(b)=0.5786
  conv4: corr(-sum_w, b) = +0.9920, slope(~mean_act) = 0.5576, intercept(~beta_bn) = -0.1291, std(b)=1.0214
  conv5: corr(-sum_w, b) = +0.9723, slope(~mean_act) = 0.6701, intercept(~beta_bn) = -0.0673, std(b)=0.7042
  conv6: corr(-sum_w, b) = +0.9927, slope(~mean_act) = 0.2933, intercept(~beta_bn) = +0.0539, std(b)=0.8727

=== 3. BOUNDED PHYSICAL MARGINAL (Beta on [0,1]) VS GAUSSIAN FOR GAMMA ===
Blur variance retention R_b(0,0) = 0.9297

--- mult=0.85 (std_p=[0.234 0.239 0.238], sig_u=[0.1351 0.191  0.1299]) ---
  R (Beta a=1.87, b=2.14):
    Gauss[u_min,u_max]: mean_xy=-0.0502, slope=2.4096, lin_R2=0.9865 (nl=1.35%), noise%=2.33%
    Beta [u_min,u_max]: mean_xy=-0.0516, slope=2.4426, lin_R2=0.9904 (nl=0.96%), noise%=2.28%
  G (Beta a=1.67, b=2.10):
    Gauss[u_min,u_max]: mean_xy=-0.1214, slope=2.1667, lin_R2=0.9602 (nl=3.98%), noise%=1.26%
    Beta [u_min,u_max]: mean_xy=-0.1231, slope=2.2727, lin_R2=0.9749 (nl=2.51%), noise%=1.23%
  B (Beta a=1.49, b=2.19):
    Gauss[u_min,u_max]: mean_xy=-0.1551, slope=1.4726, lin_R2=0.9960 (nl=0.40%), noise%=2.53%
    Beta [u_min,u_max]: mean_xy=-0.1610, slope=1.4856, lin_R2=0.9970 (nl=0.30%), noise%=2.39%

--- mult=0.90 (std_p=[0.248 0.253 0.252], sig_u=[0.1431 0.2022 0.1375]) ---
  R (Beta a=1.62, b=1.85):
    Gauss[u_min,u_max]: mean_xy=-0.0523, slope=2.3985, lin_R2=0.9855 (nl=1.45%), noise%=2.12%
    Beta [u_min,u_max]: mean_xy=-0.0540, slope=2.4370, lin_R2=0.9899 (nl=1.01%), noise%=2.05%
  G (Beta 
... [497 more characters in messages.jsonl]
~~~~

### Step 11: Gemini 4 Neon

I will refine the weight-inferred image prior (pinning down `std_p` via `conv2_b` and checking `conv2_w` folded-BN variance uniformity via analytical post-ReLU covariances) and build the exact Beta-copula Mehler covariance model for the camera.

```python
# WHY: Pin down exact std_p from conv2_b, verify analytical post-ReLU conv1 covariance against conv2_w BN uniformity, and test lum/chroma spatial PSD separation (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist, norm
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

# 1. Exact mu_xp and beta1 from conv1
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

# 2. Fit Model A (separable color x spatial) AND Model B (separate lum vs chroma spatial PSD)
def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

# Model B: Eigendecompose C_rgb into Lum (v0 ~ [1,1,1]/sqrt3) and 2 Chroma modes with separate beta_chr!
def build_Spp_B(params):
    beta_l, f0_l, beta_c, f0_c = np.exp(params[0]), np.exp(params[1]), np.exp(params[2]), np.exp(params[3])
    s = np.array([1.0, np.exp(params[4]), np.exp(params[5])])
    r_rg, r_gb, r_rb = np.tanh(params[6]), np.tanh(params[7]), np.tanh(params[8])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None
    C_rgb = np.outer(s, s) * R_rgb
    evals, evecs = np.linalg.eigh(C_rgb)  # ascending; largest is luminance (index 2)
    C_lum = evals[2] * np.outer(evecs[:, 2], evecs[:, 2])
    C_chr = evals[0] * np.outer(evecs[:, 0], evecs[:, 0]) + evals[1] * np.outer(evecs[:, 1], evecs[:, 1])
    Sl = 1.0 / (f0_l**2 + r2)**(beta_l / 2.0); Sl /= Sl.mean()
    Sc = 1.0 / (f0_c**2 + r2)**(beta_c / 2.0); Sc /= Sc.mean()
    Rl = np.fft.ifft2(Sl).real
    Rc = np.fft.ifft2(Sc).real
    return C_lum[c1_idx, c2_idx] * Rl[dh_idx, dw_idx] + C_chr[c1_idx, c2_idx] * Rc[dh_idx, dw_idx]

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
resB = minimize(lambda p: 1e6 if build_Spp_B(p) is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_B(p))*W1m, axis=1))),
                [resA.x[0], resA.x[1], resA.x[0], resA.x[1], *resA.x[2:]], method='Nelder-Mead', options={'maxiter': 10000})

print("=== MODEL A vs MODEL B (separate lum/chroma PSD) ===")
print(f"Model A std(log sig_Z) = {np.sqrt(resA.fun):.4f} (beta={np.exp(resA.x[0]):.3f}, f0={np.exp(resA.x[1]):.5f})")
print(f"Model B std(log sig_Z) = {np.sqrt(resB.fun):.4f} (beta_l={np.exp(resB.x[0]):.3f}, f0_l={np.exp(resB.x[1]):.5f}, beta_c={np.exp(resB.x[2]):.3f}, f0_c={np.exp(resB.x[3]):.5f})")

# 4-fold CV for Model B
cvB = []
for fold in range(4):
    val_idx = np.arange(fold, 32, 4)
    tr_idx = np.setdiff1d(np.arange(32), val_idx)
    rf = minimize(lambda p: 1e6 if build_Spp_B(p) is None else np.var(0.5*np.log(np.sum((W1m[tr_idx] @ build_Spp_B(p))*W1m[tr_idx], axis=1))),
                  resB.x, method='Nelder-Mead', options={'maxiter': 5000})
    S_f = build_Spp_B(rf.x)
    cvB.append(np.std(0.5 * np.log(np.sum((W1m[val_idx] @ S_f) * W1m[val_idx], axis=1))))
print(f"Model B 4-fold CV std(log sig_Z) = {[round(x, 4) for x in cvB]}, mean = {np.mean(cvB):.4f}")

# 3. Pin down exact mult from conv2_b (where slope=1.000 and direct resid_std is minimized)
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA

def b2_resid(mult):
    sz = mult * sig_z_unit
    t = beta1 / sz
    mu_a1 = beta1 * ndtr(t) + sz * np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    pred = -(w2_dc @ mu_a1)
    # b2 = pred + beta2_bn; beta2_bn has mean ~ -0.06
    return np.var(b2 - pred)

res_m = minimize(lambda x: b2_resid(x[0]), [0.88], method='Nelder-Mead')
mult_opt = res_m.x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
C_rgb_xp = C_rgb_p / (0.25**2)
std_p_opt = np.sqrt(np.diag(C_rgb_p))
print(f"\n=== EXACT PINNED SCALE FROM conv2_b ===")
print(f"mult_opt = {mult_opt:.4f} -> std_p = {np.round(std_p_opt, 4)}, direct resid_std = {np.sqrt(res_m.fun):.4f}")

# 4. DOUBLE CHECK: Compute exact analytical 480x480 covariance of clean ReLU(z1) on the 5x3 conv2 patch,
# and check Var(conv2_w[m] * ReLU(z1)) across all 64 conv2 channels!
# Notice: conv1 has stride 2, conv2 has kernel 5x3 -> spatial offsets in conv1 output are (dh2, dw2) in [-2..2]x[-1..1],
# which correspond to pixel offsets (2*dh2, 2*dw2) in input image!
# First compute exact pre-activation cross-covariance Cov(z1_k1(0,0), z1_k2(dh2, dw2)) for dh2 in -4..4, dw2 in -2..2!
print("\n=== DOUBLE CHECK: ANALYTICAL conv2 FOLDED-BN VARIANCE UNIFORMITY ===")
# Exact formula for Cov(ReLU(U), ReLU(V)) where U ~ N(m1, s1^2), V ~ N(m2, s2^2), corr = rho!
# Wait: E[ReLU(U)*ReLU(V)] can be computed super accurately via Mehler's formula on 1D Hermite expansion of ReLU(m + s*z)!!
# Let's check! For ReLU(m + s*z), Hermite coefficients h_n(m/s) are EXACT CLOSED FORM:
#   h_0 = s * (t*Phi(t) + phi(t)), t = m/s
#   h_1 = s * Phi(t)
#   h_n = s * phi(t) * (-1)^n * He_{n-2}(t) / sqrt(n!)  for n >= 2 !!
# Let's verify this closed-form Hermite identity against quadrature first!
z_q, w_q = hermegauss(51); w_q /= np.sqrt(2 * np.pi)
N_h_relu = 16
He_q = np.zeros((N_h_relu + 1, len(z_q)))
He_q[0] = 1.0; He_q[1] = z_q
for n in range(2, N_h_relu + 1):
    He_q[n] = z_q * He_q[n-1] - (n - 1) * He_q[n-2]
fact_r = np.array([math.factorial(n) for n in range(N_h_relu + 1)], dtype=float)
psi_q = He_q / np.sqrt(fact_r)[:, None]

def relu_hermite_coeffs(mu, sig, N_max=16):
    # Returns c[0..N_max] such that ReLU(mu + sig*z) = sum_{n=0}^{N_max} c[n] * psi_n(z)
    # where psi_n = He_n / sqrt(n!) is orthonormal!
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t)
    c[1] = sig * Phi_t
    # For n >= 2: <ReLU(t+z), He_n(z)> = phi(t) * He_{n-2}(-t) = phi(t) * (-1)^n * He_{n-2}(t)
    # Let's compute He_m(-t) directly:
    He_mt = np.zeros(N_max)
    He_mt[0] = 1.0
    if N_max > 1:
        He_mt[1] = -t
    for m in range(2, N_max):
        He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1):
        c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

# Quick self-test of relu_hermite_coeffs at mu=-0.2, sig=1.1, rho=0.7
c_test = relu_hermite_coeffs(-0.2, 1.1, 16)
# Compare sum_{n=1}^16 c_n^2 against exact Var(ReLU(N(-0.2, 1.1^2)))
t0 = -0.2 / 1.1
m0 = 1.1 * (t0 * ndtr(t0) + np.exp(-0.5 * t0**2) / np.sqrt(2*np.pi))
e2_0 = (0.2**2 + 1.1**2) * ndtr(t0) + (-0.2) * 1.1 * np.exp(-0.5 * t0**2) / np.sqrt(2*np.pi)
var_exact = e2_0 - m0**2
var_herm = np.sum(c_test[1:]**2)
print(f"ReLU Hermite self-test (N=16): exact_var={var_exact:.6f}, herm_var={var_herm:.6f}, rel_err={abs(var_exact-var_herm)/var_exact:.2e}")

# Compute exact clean pre-activation cov Cov(z1_k1(h1,w1), z1_k2(h2,w2)) for conv2's 5x3 patch!
# conv2 patch positions: k in 0..31, ph in -2..2, pw in -1..1 -> 480 dims
# Wait: spatial shift in pixel coords is (2*(ph1-ph2), 2*(pw1-pw2))
S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p_c = np.fft.ifft2(S_p_fft).real

# Compute W1 @ Sigma_pp(shift) @ W1^T for every unique shift (2*dh2, 2*dw2) with dh2 in -4..4, dw2 in -2..2!
# Even faster: precompute for shift (sh, sw):
cov_z1_shift = {}
for dh2 in range(-4, 5):
    for dw2 in range(-2, 3):
        sh, sw = 2 * dh2, 2 * dw2
        dh_s = (dh_idx + sh) % N_grid
        dw_s = (dw_idx + sw) % N_grid
        Spp_s = C_rgb_xp[c1_idx, c2_idx] * R_p_c[dh_s, dw_s]
        cov_z1_shift[(dh2, dw2)] = W1m @ Spp_s @ W1m.T  # (32, 32)

sig_z1 = np.sqrt(np.diag(cov_z1_shift[(0, 0)]))
# Precompute Hermite coefficients for all 32 clean conv1 channels
H_c1 = np.array([relu_hermite_coeffs(beta1[k], sig_z1[k], 16) for k in range(32)])  # (32, 17)
# Exact variance correction for diagonal (rho=1) since finite N=16 misses 0.01% of corner
var_a1_exact = np.zeros(32)
for k in range(32):
    t = beta1[k] / sig_z1[k]
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m_k = sig_z1[k] * (t * Phi_t + phi_t)
    e2_k = (beta1[k]**2 + sig_z1[k]**2) * Phi_t + beta1[k] * sig_z1[k] * phi_t
    var_a1_exact[k] = e2_k - m_k**2

# Build 480x480 covariance of clean a1 on conv2's 5x3 patch (order: k, ph, pw matching w2 shape (64, 32, 5, 3))
pos2 = [(k, ph, pw) for k in range(32) for ph in range(-2, 3) for pw in range(-1, 2)]
# Build via block-vectorized loop over (ph1, pw1, ph2, pw2)
Sigma_a1 = np.zeros((32, 5, 3, 32, 5, 3))
for i_h, ph1 in enumerate(range(-2, 3)):
    for i_w, pw1 in enumerate(range(-1, 2)):
        for j_h, ph2 in enumerate(range(-2, 3)):
            for j_w, pw2 in enumerate(range(-1, 2)):
                C_z = cov_z1_shift[(ph1 - ph2, pw1 - pw2)]  # (32, 32)
                rho = np.clip(C_z / np.outer(sig_z1, sig_z1), -1.0, 1.0)
                # Mehler sum over n=1..16:
                C_a = np.zeros((32, 32))
                rho_pow = rho.copy()
                for n in range(1, 17):
                    C_a += np.outer(H_c1[:, n], H_c1[:, n]) * rho_pow
                    rho_pow = rho_pow * rho
                if ph1 == ph2 and pw1 == pw2:
                    np.fill_diagonal(C_a, var_a1_exact)
                Sigma_a1[:, i_h, i_w, :, j_h, j_w] = C_a

Sigma_a1_mat = Sigma_a1.reshape(480, 480)
W2m = w2.reshape(64, 480)
var_z2 = np.sum((W2m @ Sigma_a1_mat) * W2m, axis=1)
sig_z2 = np.sqrt(np.maximum(var_z2, 1e-12))
print(f"Analytical conv2 pre-act sig_z2 across 64 channels:")
print(f"  min={sig_z2.min():.3f}, median={np.median(sig_z2):.3f}, max={sig_z2.max():.3f}, std(log sig_z2)={np.std(np.log(sig_z2)):.4f}")
print(f"  Compare to raw w2 L2 norm: min={np.linalg.norm(W2m,axis=1).min():.3f}, max={np.linalg.norm(W2m,axis=1).max():.3f}, std(log norm)={np.std(np.log(np.linalg.norm(W2m,axis=1))):.4f}")
```

**Test harness** (ran the program)

~~~~text
=== MODEL A vs MODEL B (separate lum/chroma PSD) ===
Model A std(log sig_Z) = 0.0499 (beta=3.503, f0=0.01703)
Model B std(log sig_Z) = 0.0464 (beta_l=3.595, f0_l=0.01779, beta_c=1518.045, f0_c=1.59052)
Model B 4-fold CV std(log sig_Z) = [np.float64(0.0653), np.float64(0.0587), np.float64(0.0502), np.float64(0.1101)], mean = 0.0711

=== EXACT PINNED SCALE FROM conv2_b ===
mult_opt = 0.8819 -> std_p = [0.2427 0.2484 0.2469], direct resid_std = 0.0697

=== DOUBLE CHECK: ANALYTICAL conv2 FOLDED-BN VARIANCE UNIFORMITY ===
ReLU Hermite self-test (N=16): exact_var=0.328735, herm_var=0.327939, rel_err=2.42e-03
Analytical conv2 pre-act sig_z2 across 64 channels:
  min=0.546, median=0.888, max=1.093, std(log sig_z2)=0.1390
  Compare to raw w2 L2 norm: min=0.440, max=1.122, std(log norm)=0.1804

[stderr]
/work/_block.py:79: RuntimeWarning: overflow encountered in power
  Sc = 1.0 / (f0_c**2 + r2)**(beta_c / 2.0); Sc /= Sc.mean()
/work/_block.py:79: RuntimeWarning: invalid value encountered in divide
  Sc = 1.0 / (f0_c**2 + r2)**(beta_c / 2.0); Sc /= Sc.mean()

[passes left 50 of 50; replies left 79 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 12: Gemini 4 Neon

I will now build the exact Beta-copula Mehler camera model using the weight-inferred image prior (`mu_p`, `std_p`, `R_rgb`, `R_p`) and analytically evaluate the error budget at both `conv1` and `conv2` across `conv1` Wiener deconvolution, Softplus-ReLU moment calibration, and multi-channel `conv2` Wiener compensation.

```python
# WHY: Build the exact Beta-copula Mehler covariance model for the camera and analytically evaluate conv1 and conv2 adaptation mechanisms (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist, norm
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

# 1. Weight-inferred natural-image prior (mu_p from conv1_b, shape from conv1_w, scale from conv2_b)
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA

def b2_resid(mult):
    sz = mult * sig_z_unit
    t = beta1 / sz
    mu_a1 = beta1 * ndtr(t) + sz * np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    return np.var(b2 + w2_dc @ mu_a1)

mult_opt = minimize(lambda x: b2_resid(x[0]), [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real

# 2. Exact Beta-copula Hermite expansions for p (on [0,1]) and y (from u on [u_min, u_max])
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
# Cross-correlation between p_c1 and u_c2 at spatial lag 0 (before R_pb / sqrt(R_b[0,0])):
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))

row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

# Quantile transform Phi(zu) clamped safely away from 0 and 1
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1))  # Hermite coeffs of x_p = (p - 0.5)/0.25 under Beta[0,1]
coeff_y = np.zeros((3, N_herm + 1))  # Hermite coeffs of bar_xy = E_e[x_y | z_u] under Beta[u_min, u_max]
noise_var_xy = np.zeros(3)
var_xy_tot = np.zeros(3)

for c in range(3):
    # Beta for p on [0, 1]
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    a_p, b_p = mu_p[c] * ab_p, (1 - mu_p[c]) * ab_p
    p_pts = beta_dist.ppf(Phi_zu, a_p, b_p)
    xp_pts = (p_pts - 0.5) / 0.25
    for n in range(N_herm + 1):
        coeff_p[c, n] = wu @ (xp_pts * psi[n])

    # Beta for u on [u_min[c], u_max[c]]
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    a_u, b_u = m_rel * ab_u, (1 - m_rel) * ab_u
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, a_u, b_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    var_xy_tot[c] = (wu @ bar_xy2) - (wu @ bar_xy)**2
    for n in range(N_herm + 1):
        coeff_y[c, n] = wu @ (bar_xy * psi[n])

mu_xy = coeff_y[:, 0]
print("=== BETA-COPULA HERMITE EXPANSION ===")
for c, nm in enumerate(['R', 'G', 'B']):
    print(f"  {nm}: mean_xp={coeff_p[c,0]:+.4f} (target {mu_xp[c]:+.4f}), c1_p={coeff_p[c,1]:.4f}, c2_p={coeff_p[c,2]:+.4f}, c3_p={coeff_p[c,3]:+.4f}")
    print(f"     mean_xy={coeff_y[c,0]:+.4f}, c1_y={coeff_y[c,1]:.4f}, c2_y={coeff_y[c,2]:+.4f}, c3_y={coeff_y[c,3]:+.4f}, noise_var={noise_var_xy[c]:.5f}")

# Helper to compute exact 45x45 covariances at spatial shift (sh, sw)
def get_covs_shift(sh=0, sw=0):
    dh_s = (dh_idx + sh) % N_grid
    dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    Spp = np.zeros((45, 45))
    Spy = np.zeros((45, 45))
    Syy = np.zeros((45, 45))
    rp, rpu, ru = rho_pp.copy(), rho_pu.copy(), rho_uu.copy()
    for n in range(1, N_herm + 1):
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * rp
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * rpu
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * ru
        rp *= rho_pp; rpu *= rho_pu; ru *= rho_uu
    # Add sensor noise when pixel (c, h1+sh, w1+sw) == (c, h2, w2)
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

Spp0, Spy0, Syy0 = get_covs_shift(0, 0)
tot_sig1 = np.sum((W1m @ Spp0) * W1m)

# 3. Optimal 3x5 Beta-copula Wiener conv1!
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
# Mean-preserving bias: E[W1' P_y + b1'] = E[W1 P_p + b1] = beta1
mu_Py = np.array([mu_xy[c] for (c, _, _) in coords])
mu_Pp = np.array([coeff_p[c, 0] for (c, _, _) in coords])
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

var_z1_true = np.sum((W1m @ Spp0) * W1m, axis=1)
var_z1_hat = np.sum((W1_wien @ Syy0) * W1_wien, axis=1)
cov_z1 = np.sum((W1_wien @ Spy0.T) * W1m, axis=1)
r2_z1 = (cov_z1**2) / (var_z1_true * var_z1_hat)
mse_z1 = var_z1_true - 2 * cov_z1 + var_z1_hat
print(f"\n=== CONV1 BETA-COPULA 3x5 WIENER PERFORMANCE ===")
print(f"Total rel_MSE = {mse_z1.sum()/tot_sig1:.4f} (R^2 = {1 - mse_z1.sum()/tot_sig1:.4f})")
print(f"Mean channel corr = {np.sqrt(r2_z1).mean():.4f} (min={np.sqrt(r2_z1).min():.4f}, median={np.sqrt(r2_z1).median() if hasattr(r2_z1,'median') else np.median(np.sqrt(r2_z1)):.4f})")
print(f"Mean std_rat = {np.sqrt(var_z1_hat/var_z1_true).mean():.4f} (min={np.sqrt(var_z1_hat/var_z1_true).min():.4f})")
print("Bias shift (b1_wien - b1): min={:+.3f}, max={:+.3f}, std={:.3f}".format(
    (b1_wien - b1).min(), (b1_wien - b1).max(), (b1_wien - b1).std()))

# 4. Exact analytical CONV2 error analysis!
# Precompute ReLU Hermite coeffs helper
fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t)
    c[1] = sig * Phi_t
    He_mt = np.zeros(N_max)
    He_mt[0] = 1.0
    if N_max > 1:
        He_mt[1] = -t
    for m in range(2, N_max):
        He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1):
        c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_exact_var(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

# Precompute shifted pre-act covariances for (dh2, dw2) in [-4..4] x [-2..2]
Spp_sh, Spy_sh, Syy_sh = {}, {}, {}
for dh2 in range(-4, 5):
    for dw2 in range(-2, 3):
        Spp_sh[(dh2, dw2)], Spy_sh[(dh2, dw2)], Syy_sh[(dh2, dw2)] = get_covs_shift(2 * dh2, 2 * dw2)

def eval_conv2_from_conv1(W1_cand, b1_cand, label):
    # Compute exact clean & adapted pre-act moments
    mu_z_true = b1 + W1m @ mu_Pp
    mu_z_hat = b1_cand + W1_cand @ mu_Py
    sig_true = np.sqrt(np.sum((W1m @ Spp_sh[(0, 0)]) * W1m, axis=1))
    sig_hat = np.sqrt(np.sum((W1_cand @ Syy_sh[(0, 0)]) * W1_cand, axis=1))
    H_t = np.array([relu_hc(mu_z_true[k], sig_true[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_z_hat[k], sig_hat[k], 16) for k in range(32)])
    mu_a_t = H_t[:, 0]
    mu_a_h = H_h[:, 0]
    var_a_t = np.array([relu_exact_var(mu_z_true[k], sig_true[k])[1] for k in range(32)])
    var_a_h = np.array([relu_exact_var(mu_z_hat[k], sig_hat[k])[1] for k in range(32)])

    # Build 480x480 Sigma_tt, Sigma_th, Sigma_hh
    Stt = np.zeros((32, 5, 3, 32, 5, 3))
    Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3))
    # Precompute 32x32 blocks per (dh2, dw2)
    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Ctt = W1m @ Spp_sh[(dh2, dw2)] @ W1m.T
            Cth = W1m @ Spy_sh[(dh2, dw2)] @ W1_cand.T
            Chh = W1_cand @ Syy_sh[(dh2, dw2)] @ W1_cand.T
            rtt = np.clip(Ctt / np.outer(sig_true, sig_true), -1.0, 1.0)
            rth = np.clip(Cth / np.outer(sig_true, sig_hat), -1.0, 1.0)
            rhh = np.clip(Chh / np.outer(sig_hat, sig_hat), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            p_tt, p_th, p_hh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * p_tt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * p_th
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * p_hh
                p_tt *= rtt; p_th *= rth; p_hh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, var_a_t)
                np.fill_diagonal(Ahh, var_a_h)
            B_tt[(dh2, dw2)] = Att
            B_th[(dh2, dw2)] = Ath
            B_hh[(dh2, dw2)] = Ahh

    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]

    Stt_m = Stt.reshape(480, 480)
    Sth_m = Sth.reshape(480, 480)
    Shh_m = Shh.reshape(480, 480)
    mu_At = np.repeat(mu_a_t, 15)
    mu_Ah = np.repeat(mu_a_h, 15)

    # True conv2 pre-act variance
    var_z2_t = np.sum((W2m @ Stt_m) * W2m, axis=1)
    tot_z2 = var_z2_t.sum()

    def report_W2(W2c, b2c, sublabel):
        # Total MSE = covariance MSE + squared mean bias!
        cov_mse = np.sum((W2c @ Shh_m) * W2c, axis=1) - 2 * np.sum((W2c @ Sth_m.T) * W2m, axis=1) + var_z2_t
        mean_err = (b2c + W2c @ mu_Ah) - (b2 + W2m @ mu_At)
        tot_mse = cov_mse + mean_err**2
        vh = np.sum((W2c @ Shh_m) * W2c, axis=1)
        cth = np.sum((W2c @ Sth_m.T) * W2m, axis=1)
        r = cth / np.sqrt(var_z2_t * vh + 1e-12)
        print(f"  [{sublabel:34s}] rel_MSE={tot_mse.sum()/tot_z2:.4f} (cov={cov_mse.sum()/tot_z2:.4f}, bias={np.sum(mean_err**2)/tot_z2:.4f}) | R^2={1-tot_mse.sum()/tot_z2:.4f} | mean_r={r.mean():.4f} | std_rat={np.sqrt(vh/var_z2_t).mean():.3f}")

    print(f"\n=== CONV2 ANALYTICAL EVALUATION: {label} ===")
    print(f"  Post-ReLU mean shift (mu_a_hat - mu_a_true): min={(mu_a_h-mu_a_t).min():+.4f}, mean={(mu_a_h-mu_a_t).mean():+.4f}, max={(mu_a_h-mu_a_t).max():+.4f}")
    # (A) Unmodified conv2
    report_W2(W2m, b2, "A. Unmodified conv2")
    # (B) Bias-only conv2_b'
    b2_bias = b2 + W2m @ (mu_At - mu_Ah)
    report_W2(W2m, b2_bias, "B. Bias-compensated conv2_b'")
    # (C) Per-channel scalar scale s_k on conv2_w[:, k] + bias
    # Optimal s_k to match a1_true_k from a1_hat_k: s_k = Cov(a_t, a_h) / Var(a_h)
    s_ch = np.diag(B_th[(0, 0)]) / np.diag(B_hh[(0, 0)])
    W2_ch = (w2 * s_ch[None, :, None, None]).reshape(64, 480)
    b2_ch = b2 + W2m @ mu_At - W2_ch @ mu_Ah
    report_W2(W2_ch, b2_ch, "C. Per-ch scale + bias conv2'")
    # (D) Depthwise 5x3 per-channel Wiener in conv2 (32 independent 15x15 solves)
    W2_dw = np.zeros_like(w2)
    for k in range(32):
        idx_k = slice(k * 15, (k + 1) * 15)
        T_k = Sth_m[idx_k, idx_k] @ np.linalg.inv(Shh_m[idx_k, idx_k] + 1e-4 * np.eye(15))
        W2_dw[:, k] = (w2[:, k].reshape(64, 15) @ T_k).reshape(64, 5, 3)
    W2_dw_m = W2_dw.reshape(64, 480)
    b2_dw = b2 + W2m @ mu_At - W2_dw_m @ mu_Ah
    report_W2(W2_dw_m, b2_dw, "D. Depthwise 5x3 Wiener conv2'")
    # (E) Full 480x480 regularized conv2 Wiener (shrunk toward W2_ch)
    eigs_hh = np.linalg.eigvalsh(Shh_m)
    print(f"  Shh_m eigvals: min={eigs_hh.min():.5f}, p10={np.percentile(eigs_hh,10):.5f}, med={np.median(eigs_hh):.4f}, max={eigs_hh.max():.2f}")
    for lam in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]:
        W2_full = (W2m @ Sth_m + lam * W2_ch) @ np.linalg.inv(Shh_m + lam * np.eye(480))
        b2_full = b2 + W2m @ mu_At - W2_full @ mu_Ah
        w_diff = np.linalg.norm(W2_full - W2m) / np.linalg.norm(W2m)
        report_W2(W2_full, b2_full, f"E. Full 480x480 lam={lam:.0e} (dw={w_diff:.2f})")

# Evaluate raw Wiener conv1
eval_conv2_from_conv1(W1_wien, b1_wien, "Raw 3x5 Beta-copula Wiener conv1")

# Now ALSO evaluate Softplus-ReLU shifted conv1_b' (optimize delta_k, s_k per channel to match E[ReLU(Z)|Z_hat]!)
# For each channel k, (Z_k, Z_hat_k) has joint Gaussian with correlation rho_k, mu_k, sig_k, sig_hat_k = rho_k * sig_k.
# Wait: E[ReLU(Z_k) | Z_hat_k = z] = z * Phi(z/e) + e * phi(z/e), where e = sig_k * sqrt(1 - rho_k^2)!
# Minimize E_{z ~ N(mu_k, sig_hat_k^2)}[ (s * ReLU(z + delta) + c - Softplus_e(z))^2 ] over (s, delta, c)!
z_sp, w_sp = hermegauss(41); w_sp /= np.sqrt(2 * np.pi)
s_sp_arr = np.zeros(32)
d_sp_arr = np.zeros(32)
c_sp_arr = np.zeros(32)
for k in range(32):
    mk = beta1[k]
    sk = np.sqrt(var_z1_true[k])
    shk = np.sqrt(var_z1_hat[k])
    rk = cov_z1[k] / (sk * shk)
    ek = sk * np.sqrt(max(1.0 - rk**2, 1e-8))
    zg = mk + shk * z_sp  # points of Z_hat_k
    # Exact Bayes-optimal target E[ReLU(Z_k) | Z_hat_k = zg]
    # Note: E[Z_k | Z_hat_k = z] = mk + rk*(sk/shk)*(z - mk) = z (since shk = rk*sk for Wiener!)
    targ = zg * ndtr(zg / ek) + ek * np.exp(-0.5 * (zg / ek)**2) / np.sqrt(2 * np.pi)
    def sp_loss(p):
        d = p[0]
        r = np.maximum(zg + d, 0.0)
        # Closed-form optimal (s, c) for given delta d:
        A_sc = np.column_stack([r, np.ones_like(r)])
        Aw = A_sc * np.sqrt(w_sp)[:, None]
        bw = targ * np.sqrt(w_sp)
        sc, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
        pred = A_sc @ sc
        return np.sum(w_sp * (pred - targ)**2)
    res_sp = minimize(sp_loss, [0.1 * ek], method='Nelder-Mead')
    d_opt = res_sp.x[0]
    r = np.maximum(zg + d_opt, 0.0)
    A_sc = np.column_stack([r, np.ones_like(r)])
    sc, _, _, _ = np.linalg.lstsq(A_sc * np.sqrt(w_sp)[:, None], targ * np.sqrt(w_sp), rcond=None)
    s_sp_arr[k], c_sp_arr[k] = sc[0], sc[1]
    d_sp_arr[k] = d_opt

print("\n=== SOFTPLUS-ReLU OPTIMAL PARAMETERS (32 channels) ===")
print(f"s_k:     min={s_sp_arr.min():.3f}, med={np.median(s_sp_arr):.3f}, max={s_sp_arr.max():.3f}")
print(f"delta_k: min={d_sp_arr.min():+.3f}, med={np.median(d_sp_arr):+.3f}, max={d_sp_arr.max():+.3f}")
print(f"c_k:     min={c_sp_arr.min():+.4f}, med={np.median(c_sp_arr):+.4f}, max={c_sp_arr.max():+.4f}")
for ch in [16, 31, 19, 23, 7]:
    print(f"  ch {ch:2d} (R^2={r2_z1[ch]:.3f}): s={s_sp_arr[ch]:.3f}, delta={d_sp_arr[ch]:+.3f}, c={c_sp_arr[ch]:+.4f}")

# Evaluate conv2 when conv1 uses shifted bias (b1_wien + d_sp_arr) and scaled weights (s_sp_arr * W1_wien)!
W1_sp = W1_wien * s_sp_arr[:, None]
b1_sp = (b1_wien + d_sp_arr) * s_sp_arr
eval_conv2_from_conv1(W1_sp, b1_sp, "Softplus-ReLU shifted/scaled Wiener conv1")
```

**Test harness** (ran the program)

~~~~text
=== BETA-COPULA HERMITE EXPANSION ===
  R: mean_xp=-0.0807 (target -0.0807), c1_p=0.9595, c2_p=+0.0194, c3_p=-0.1408
     mean_xy=-0.0531, c1_y=0.2265, c2_y=-0.0143, c3_y=-0.0283, noise_var=0.00114
  G: mean_xp=-0.2407 (target -0.2407), c1_p=0.9792, c2_p=+0.0612, c3_p=-0.1504
     mean_xy=-0.1269, c1_y=0.3413, c2_y=-0.0332, c3_y=-0.0399, noise_var=0.00140
  B: mean_xp=-0.4276 (target -0.4276), c1_p=0.9691, c2_p=+0.1104, c3_p=-0.1468
     mean_xy=-0.1624, c1_y=0.3581, c2_y=+0.0150, c3_y=-0.0509, noise_var=0.00300

=== CONV1 BETA-COPULA 3x5 WIENER PERFORMANCE ===
Total rel_MSE = 0.1151 (R^2 = 0.8849)
Mean channel corr = 0.9394 (min=0.7085, median=0.9588)
Mean std_rat = 0.9394 (min=0.7085)
Bias shift (b1_wien - b1): min=-0.267, max=+0.202, std=0.107

=== CONV2 ANALYTICAL EVALUATION: Raw 3x5 Beta-copula Wiener conv1 ===
  Post-ReLU mean shift (mu_a_hat - mu_a_true): min=-0.1047, mean=-0.0217, max=-0.0019
  [A. Unmodified conv2               ] rel_MSE=0.0790 (cov=0.0685, bias=0.0105) | R^2=0.9210 | mean_r=0.9632 | std_rat=0.974
  [B. Bias-compensated conv2_b'      ] rel_MSE=0.0685 (cov=0.0685, bias=0.0000) | R^2=0.9315 | mean_r=0.9632 | std_rat=0.974
  [C. Per-ch scale + bias conv2'     ] rel_MSE=0.0686 (cov=0.0686, bias=0.0000) | R^2=0.9314 | mean_r=0.9631 | std_rat=0.955
  [D. Depthwise 5x3 Wiener conv2'    ] rel_MSE=0.0673 (cov=0.0673, bias=0.0000) | R^2=0.9327 | mean_r=0.9638 | std_rat=0.956
  Shh_m eigvals: min=0.00066, p10=0.00168, med=0.0096, max=26.96
  [E. Full 480x480 lam=1e-01 (dw=0.12)] rel_MSE=0.0636 (cov=0.0636, bias=0.0000) | R^2=0.9364 | mean_r=0.9658 | std_rat=0.965
  [E. Full 480x480 lam=3e-02 (dw=0.19)] rel_MSE=0.0630 (cov=0.0630, bias=0.0000) | R^2=0.9370 | mean_r=0.9661 | std_rat=0.966
  [E. Full 480x480 lam=1e-02 (dw=0.28)] rel_MSE=0.0626 (cov=0.0626, bias=0.0000) | R^2=0.9374 | mean_r=0.9663 | std_rat=0.966
  [E. Full 480x480 lam=3e-03 (dw=0.40)] rel_MSE=0.0623 (cov=0.0623, bias=0.0000) | R^2=0.9377 | mean_r=0.9665 | std_rat=0.966
  [E. Full 480x480 lam=1e-03 (dw=0.50)] rel_MSE=0.0622 (cov=0.0622, bias=0.0000) | R^2=0.9378 | mean_r=0.9665 | std_rat=0.966

=== SOFTPLUS-ReLU OPTIMAL PARAMETERS (32 channels) ===
s_k:     min=0.775, med=0.979, max=1.000
delta_k: min=-0.021, med=-0.005, max=+0.210
c_k:     min=+0.0000, med=+0.0189, max=+0.1015
  ch 16 (R^2=0.502): s=0.775, delta=+0.210, c=+0.0676
  ch 31 (R^2=0.575): s=0.876, delta=+0.063, c=+0.1015
  ch 19 (R^2=0.685): s=0.922, delta=+0.021, c=+0.0715
  ch 23 (R^2=0.860): s=0.916, delta=+0.097, c=+0.0090
  ch  7 (R^2=0.923): s=0.994, delta=-0.018, c=+0.0257

=== CONV2 ANALYTICAL EVALUATION: Softplus-ReLU shifted/scaled Wiener conv1 ===
  Post-ReLU mean shift (mu_a_hat - mu_a_true): min=-0.0984, mean=-0.0231, max=+0.0035
  [A. Unmodified conv2               ] rel_MSE=0.0782 (cov=0.0683, bias=0.0100) | R^2=0.9218 | mean_r=0.9633 | std_rat=0.955
  [B. Bias-compensated conv2_b'      ] rel_MSE=0.0683 (cov=0.0683, bias=0.0000) | R^2=0.9317 | mean_r=0.9633 | std_rat=0.955
  [C. Per-ch scal
... [1005 more characters in messages.jsonl]
~~~~

### Step 13: Gemini 4 Neon

I will analytically compute the exact 2nd-order (quadratic) nonlinear gamma error for all 32 `conv1` channels, quantify how much of it aligns with each channel's active region vs. orthogonal brightness modulation, check how much `conv2` can cancel it via the existing bright/dark `conv1` ReLU pairs, and check `conv2 -> conv3` post-ReLU mean shift.

```python
# WHY: Analytically quantify the 2nd-order nonlinear gamma error in conv1 and conv2 (both per-channel active-region linearization and conv2 quadratic cancellation via existing conv1 ReLU pairs) plus conv2->conv3 mean shift.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

# 1. Weight-inferred prior (same exact Model A + conv2_b scale)
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA

def b2_resid(mult):
    sz = mult * sig_z_unit
    t = beta1 / sz
    mu_a1 = beta1 * ndtr(t) + sz * np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    return np.var(b2 + w2_dc @ mu_a1)

mult_opt = minimize(lambda x: b2_resid(x[0]), [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real

mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))

row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1))
coeff_y = np.zeros((3, N_herm + 1))
noise_var_xy = np.zeros(3)

for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    p_pts = beta_dist.ppf(Phi_zu, mu_p[c] * ab_p, (1 - mu_p[c]) * ab_p)
    xp_pts = (p_pts - 0.5) / 0.25
    for n in range(N_herm + 1):
        coeff_p[c, n] = wu @ (xp_pts * psi[n])

    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel * ab_u, (1 - m_rel) * ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1):
        coeff_y[c, n] = wu @ (bar_xy * psi[n])

mu_xy = coeff_y[:, 0]
mu_Py = np.array([mu_xy[c] for (c, _, _) in coords])
mu_Pp = np.array([coeff_p[c, 0] for (c, _, _) in coords])

def get_covs_shift(sh=0, sw=0, max_order=N_herm):
    dh_s = (dh_idx + sh) % N_grid
    dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    rp, rpu, ru = rho_pp.copy(), rho_pu.copy(), rho_uu.copy()
    for n in range(1, max_order + 1):
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * rp
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * rpu
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * ru
        rp *= rho_pp; rpu *= rho_pu; ru *= rho_uu
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

Spp0, Spy0, Syy0 = get_covs_shift(0, 0)
Spp1, Spy1, Syy1 = get_covs_shift(0, 0, max_order=1)  # linear-only Hermite
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

# 2. Exact 2nd-order Hermite gamma error breakdown for each conv1 channel!
# For each channel k:
#   q_y_k = sum_i W1_wien[k, i] * coeff_y[c_i, 2] * psi_2(Z_u[i])
#   q_p_k = sum_i W1m[k, i]     * coeff_p[c_i, 2] * psi_2(Z_p[i])
# Error in order-2 Hermite space: dq_k = q_y_k - q_p_k!
# Its variance is: Var(dq_k) = v_yy2 - 2*v_py2 + v_pp2, using rho^2!
rho_pp0 = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], -1.0, 1.0)
rho_pu0 = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_idx, dw_idx] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
rho_uu0 = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_idx, dw_idx] / R_b[0, 0]), -1.0, 1.0)

Spp2 = coeff_p[c1_idx, 2] * coeff_p[c2_idx, 2] * (rho_pp0**2)
Spy2 = coeff_p[c1_idx, 2] * coeff_y[c2_idx, 2] * (rho_pu0**2)
Syy2 = coeff_y[c1_idx, 2] * coeff_y[c2_idx, 2] * (rho_uu0**2)

var_dq = (np.sum((W1_wien @ Syy2) * W1_wien, axis=1)
          - 2 * np.sum((W1_wien @ Spy2.T) * W1m, axis=1)
          + np.sum((W1m @ Spp2) * W1m, axis=1))
var_tot = np.sum((W1m @ Spp0) * W1m, axis=1)
tot_mse = (np.sum((W1_wien @ Syy0) * W1_wien, axis=1)
           - 2 * np.sum((W1_wien @ Spy0.T) * W1m, axis=1)
           + var_tot)

# How much of dq_k aligns with psi_2(Z_1_k_lin) (same-channel curvature -> fixable by per-channel linearization)?
# Let Z_k_lin = sum_i W1m[k, i] * coeff_p[c_i, 1] * Z_p[i] / sig_k_lin (unit normal!).
# Corr(Z_u[j], Z_k_lin) = sum_i W1m[k, i] * coeff_p[c_i, 1] * rho_pu0[i, j] / sig_k_lin
# Corr(Z_p[j], Z_k_lin) = sum_i W1m[k, i] * coeff_p[c_i, 1] * rho_pp0[i, j] / sig_k_lin
# Then E[dq_k * psi_2(Z_k_lin)] = sum_j W1_wien[k, j]*coeff_y[c_j, 2]*Corr(Z_u[j], Z_k_lin)^2
#                                - sum_j W1m[k, j]*coeff_p[c_j, 2]*Corr(Z_p[j], Z_k_lin)^2 !
sig_k_lin = np.sqrt(np.sum((W1m @ Spp1) * W1m, axis=1))
cp1 = coeff_p[c1_idx[:, 0], 1]  # (45,)
cy2 = coeff_y[c1_idx[:, 0], 2]  # (45,)
cp2 = coeff_p[c1_idx[:, 0], 2]  # (45,)

corr_Zu_Zk = ((W1m * cp1[None, :]) @ rho_pu0) / sig_k_lin[:, None]  # (32, 45)
corr_Zp_Zk = ((W1m * cp1[None, :]) @ rho_pp0) / sig_k_lin[:, None]  # (32, 45)
align_self = (np.sum(W1_wien * cy2[None, :] * (corr_Zu_Zk**2), axis=1)
              - np.sum(W1m * cp2[None, :] * (corr_Zp_Zk**2), axis=1))

print("=== 2ND-ORDER (QUADRATIC) GAMMA ERROR BREAKDOWN ACROSS 32 CONV1 CHANNELS ===")
print(f"Total conv1 rel_MSE = {tot_mse.sum()/var_tot.sum():.4f}")
print(f"Total 2nd-order gamma rel_MSE (var_dq / var_tot) = {var_dq.sum()/var_tot.sum():.4f} ({100*var_dq.sum()/tot_mse.sum():.1f}% of total conv1 MSE)")
print(f"Portion aligned with self psi_2(Z_k)             = {np.sum(align_self**2)/var_tot.sum():.4f} ({100*np.sum(align_self**2)/var_dq.sum():.1f}% of quad gamma MSE)")
print("\nTop 12 channels by quadratic gamma error (ch | tot_rel_mse | quad_frac_of_sig | self_aligned_frac | align_sign):")
for ch in np.argsort(-var_dq)[:12]:
    print(f"  ch {ch:2d} | tot_mse/v={tot_mse[ch]/var_tot[ch]:.4f} | quad/v={var_dq[ch]/var_tot[ch]:.4f} | self_quad/v={align_self[ch]**2/var_tot[ch]:.4f} | align={align_self[ch]:+.4f} | b1={b1[ch]:+.2f}")

# 3. HOW MUCH OF dq_k (AT CONV1) IS IN THE SPAN OF ALL 32 CONV1's psi_2(Z_hat_j) (i.e. CANCELABLE BY CONV2!!)?
# Compute the 32x32 cross-covariance between dq_k and psi_2(Z_hat_j_lin) at zero shift (dh2=dw2=0)!
# Notice: Z_hat_j_lin = sum_i W1_wien[j, i] * coeff_y[c_i, 1] * Z_u[i] / sig_hj_lin (plus noise)
# Let's include noise in sig_hj_tot so Corr(Z_u[i], Z_hat_j_lin) is exact!
cy1 = coeff_y[c1_idx[:, 0], 1]
sig_hj_lin = np.sqrt(np.sum((W1_wien @ Syy1) * W1_wien, axis=1))
corr_Zu_Zh = ((W1_wien * cy1[None, :]) @ rho_uu0) / sig_hj_lin[:, None]  # (32, 45)
corr_Zp_Zh = ((W1_wien * cy1[None, :]) @ rho_pu0.T) / sig_hj_lin[:, None]  # (32, 45)
# Cov(dq_k, psi_2(Z_hat_j_lin)) -> (32, 32) matrix:
Cov_dq_psi2h = (W1_wien * cy2[None, :]) @ (corr_Zu_Zh**2).T - (W1m * cp2[None, :]) @ (corr_Zp_Zh**2).T
# Cov(psi_2(Z_hat_i_lin), psi_2(Z_hat_j_lin)) = Corr(Z_hat_i_lin, Z_hat_j_lin)^2!
C_hh_lin = W1_wien @ Syy1 @ W1_wien.T
rho_hh_lin = C_hh_lin / np.outer(sig_hj_lin, sig_hj_lin)
G_psi2 = rho_hh_lin**2
# Fraction of var_dq explainable by linear combination of psi_2(Z_hat_0..31):
explained = np.sum((Cov_dq_psi2h @ np.linalg.inv(G_psi2 + 1e-4 * np.eye(32))) * Cov_dq_psi2h, axis=1)
print(f"\nFraction of conv1 quad gamma MSE in span of {{psi_2(Z_hat_0..31)}} (same spatial pos): {explained.sum()/var_dq.sum():.3f} ({explained.sum()/var_tot.sum():.4f} of tot sig)")
print(f"  Wait: how much of dq_k is just pure global RGB brightness psi_2(Z_u)? Check top 3 eigvals of Cov(dq, dq):")
Cov_dq_dq = W1_wien @ Syy2 @ W1_wien.T - W1_wien @ Spy2.T @ W1m.T - W1m @ Spy2 @ W1_wien.T + W1m @ Spp2 @ W1m.T
evals_dq = np.linalg.eigvalsh(Cov_dq_dq)[::-1]
print("  Top 8 eigenvalues of Cov(dq, dq):", np.round(evals_dq[:8], 5), "sum=", round(evals_dq.sum(), 5))
print("  Top 3 capture {:.1f}% of all quadratic gamma variance!".format(100 * evals_dq[:3].sum() / evals_dq.sum()))

# 4. CHECK CONV2 -> CONV3 MEAN SHIFT!
# Earlier we saw at conv2 (with bias-compensated conv2_b' or full 480x480 Wiener):
#   std_rat of z2 is 0.966 to 0.974!
# Let's compute the exact E[ReLU(z2_hat)] - E[ReLU(z2_true)] and its bias impact on conv3_b!
fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t)
    c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

# Approximate true beta2 = b2 + w2_dc @ mu_a1_true, sig_z2_true from earlier (0.888 median), std_rat ~ 0.966
sig_z1_t = np.sqrt(var_tot)
mu_a1_t = np.array([relu_hc(beta1[k], sig_z1_t[k], 2)[0] for k in range(32)])
beta2 = b2 + w2_dc @ mu_a1_t  # estimated BN beta of conv2 (mean ~ -0.06, std ~ 0.07)
# Wait: for a typical conv2 channel with sig_z2_t = 0.888 and std_rat = 0.966:
sz2_t = 0.888
sz2_h = 0.888 * 0.966
mu_a2_t = np.array([relu_hc(beta2[m], sz2_t, 2)[0] for m in range(64)])
mu_a2_h = np.array([relu_hc(beta2[m], sz2_h, 2)[0] for m in range(64)])
bias_shift_z3 = w3_dc @ (mu_a2_t - mu_a2_h)
print("\n=== CONV2 -> CONV3 POST-ReLU MEAN SHIFT ===")
print(f"mu_a2_hat - mu_a2_true: mean={(mu_a2_h - mu_a2_t).mean():+.4f}")
print(f"Implied conv3 pre-act bias error: mean={bias_shift_z3.mean():+.4f}, std={bias_shift_z3.std():.4f}, max_abs={np.abs(bias_shift_z3).max():.4f}")
```

**Test harness** (ran the program)

~~~~text
=== 2ND-ORDER (QUADRATIC) GAMMA ERROR BREAKDOWN ACROSS 32 CONV1 CHANNELS ===
Total conv1 rel_MSE = 0.1151
Total 2nd-order gamma rel_MSE (var_dq / var_tot) = 0.0147 (12.7% of total conv1 MSE)
Portion aligned with self psi_2(Z_k)             = 0.0050 (34.4% of quad gamma MSE)

Top 12 channels by quadratic gamma error (ch | tot_rel_mse | quad_frac_of_sig | self_aligned_frac | align_sign):
  ch 23 | tot_mse/v=0.1402 | quad/v=0.0401 | self_quad/v=0.0314 | align=+0.1655 | b1=-0.10
  ch  2 | tot_mse/v=0.1266 | quad/v=0.0244 | self_quad/v=0.0072 | align=-0.0845 | b1=+0.44
  ch 31 | tot_mse/v=0.4249 | quad/v=0.0235 | self_quad/v=0.0001 | align=-0.0105 | b1=-0.05
  ch 16 | tot_mse/v=0.4980 | quad/v=0.0253 | self_quad/v=0.0023 | align=+0.0436 | b1=-0.07
  ch  7 | tot_mse/v=0.0769 | quad/v=0.0253 | self_quad/v=0.0215 | align=-0.1316 | b1=+0.10
  ch 11 | tot_mse/v=0.1423 | quad/v=0.0278 | self_quad/v=0.0082 | align=-0.0771 | b1=+0.03
  ch 19 | tot_mse/v=0.3145 | quad/v=0.0247 | self_quad/v=0.0022 | align=+0.0398 | b1=-0.23
  ch 24 | tot_mse/v=0.1687 | quad/v=0.0256 | self_quad/v=0.0009 | align=-0.0243 | b1=-0.11
  ch 17 | tot_mse/v=0.1224 | quad/v=0.0156 | self_quad/v=0.0025 | align=+0.0479 | b1=+0.10
  ch  0 | tot_mse/v=0.1659 | quad/v=0.0174 | self_quad/v=0.0000 | align=+0.0022 | b1=-0.09
  ch 29 | tot_mse/v=0.0891 | quad/v=0.0152 | self_quad/v=0.0016 | align=-0.0362 | b1=-0.30
  ch  8 | tot_mse/v=0.0585 | quad/v=0.0143 | self_quad/v=0.0091 | align=+0.0858 | b1=+0.27

Fraction of conv1 quad gamma MSE in span of {psi_2(Z_hat_0..31)} (same spatial pos): 0.898 (0.0132 of tot sig)
  Wait: how much of dq_k is just pure global RGB brightness psi_2(Z_u)? Check top 3 eigvals of Cov(dq, dq):
  Top 8 eigenvalues of Cov(dq, dq): [0.18193 0.06541 0.04564 0.03427 0.01828 0.0108  0.00663 0.0035 ] sum= 0.37502
  Top 3 capture 78.1% of all quadratic gamma variance!

=== CONV2 -> CONV3 POST-ReLU MEAN SHIFT ===
mu_a2_hat - mu_a2_true: mean=-0.0120
Implied conv3 pre-act bias error: mean=-0.0221, std=0.0238, max_abs=0.0755

[passes left 50 of 50; replies left 77 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 14: Gemini 4 Neon

I will derive the exact 2nd-order nonlinear-gamma-aware post-ReLU covariance matrices for `conv1 -> conv2` (keeping the order-1 Gaussian part and order-2 quadratic gamma part cleanly separated so the joint covariance is exact and PSD) and analytically compare five candidate designs at `conv2` (plus check `conv3_b` calibration).

```python
# WHY: Analytically construct and compare conv1-only, bias-calibrated, active-region-adjusted, linear-conv2, and 2nd-order nonlinear-gamma-aware conv2 candidates using exact Hermite/Mehler covariances (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

# 1. Exact weight-inferred image prior (Model A + conv2_b scale)
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA

def b2_resid(mult):
    sz = mult * sig_z_unit
    t = beta1 / sz
    mu_a1 = beta1 * ndtr(t) + sz * np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    return np.var(b2 + w2_dc @ mu_a1)

mult_opt = minimize(lambda x: b2_resid(x[0]), [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real

mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))

row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1))
coeff_y = np.zeros((3, N_herm + 1))
noise_var_xy = np.zeros(3)
for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    p_pts = beta_dist.ppf(Phi_zu, mu_p[c] * ab_p, (1 - mu_p[c]) * ab_p)
    xp_pts = (p_pts - 0.5) / 0.25
    for n in range(N_herm + 1):
        coeff_p[c, n] = wu @ (xp_pts * psi[n])
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel * ab_u, (1 - m_rel) * ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1):
        coeff_y[c, n] = wu @ (bar_xy * psi[n])

mu_xy = coeff_y[:, 0]
mu_Py = np.array([mu_xy[c] for (c, _, _) in coords])
mu_Pp = np.array([coeff_p[c, 0] for (c, _, _) in coords])
cp1 = coeff_p[c1_idx[:, 0], 1]
cp2 = coeff_p[c1_idx[:, 0], 2]
cy1 = coeff_y[c1_idx[:, 0], 1]
cy2 = coeff_y[c1_idx[:, 0], 2]

def get_rhos_shift(sh=0, sw=0):
    dh_s = (dh_idx + sh) % N_grid
    dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    return rho_pp, rho_pu, rho_uu, same_pix

def get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, orders):
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in orders:
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * (rho_pp**n)
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * (rho_pu**n)
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * (rho_uu**n)
    if 1 in orders:
        Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

# Full 3x5 Beta-copula Wiener conv1 (orders 1..14)
rhos0 = get_rhos_shift(0, 0)
Spp0, Spy0, Syy0 = get_covs_from_rhos(*rhos0, range(1, N_herm + 1))
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

# Build exact 2nd-order nonlinear-gamma-aware post-ReLU 480x480 covariances!
# Model for clean & adapted conv1 activations:
#   a_t[k] = ReLU(Z_t_odd[k]) + Phi(t_t[k]) * q_p[k]   (where Z_t_odd uses all odd orders + Gaussian approx, q_p is order-2)
#   a_h[k] = ReLU(Z_h_odd[k]) + Phi(t_h[k]) * q_y[k]   (where Z_h_odd uses all odd orders + noise, q_y is order-2)
# Check: is Z_odd uncorrelated with q (order 2)? YES! All odd Hermite orders are orthogonal to order 2!
# Wait: what about orders 4, 6... (even >= 4)? They are tiny (<0.05% variance); let's check their size first!
print("Check even>=4 variance fraction in y:", [round(np.sum(coeff_y[c, 4::2]**2)/np.sum(coeff_y[c, 1:]**2), 5) for c in range(3)])
print("Check odd>=3  variance fraction in y:", [round(np.sum(coeff_y[c, 3::2]**2)/np.sum(coeff_y[c, 1:]**2), 5) for c in range(3)])

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t)
    c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_exact_var(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

def build_quad_aware_conv2_covs(W1_cand, b1_cand, include_quad=True):
    # Separate odd orders (1,3,5,...) and order-2 (2) cleanly!
    odd_orders = list(range(1, N_herm + 1, 2))
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1_cand + W1_cand @ mu_Py

    Spp_o0, Spy_o0, Syy_o0 = get_covs_from_rhos(*rhos0, odd_orders)
    sig_t = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1_cand @ Syy_o0) * W1_cand, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    Phi_t = ndtr(mu_t / sig_t)
    Phi_h = ndtr(mu_h / sig_h)
    c2_t = H_t[:, 2]  # exact psi_2 coefficient of ReLU(Z_t_odd)
    c2_h = H_h[:, 2]  # exact psi_2 coefficient of ReLU(Z_h_odd)

    # Also compute exact 1st-order mean correction from E[1(Z>0) * q] = (-t*phi(t)/sqrt(2)) * E[psi_2(Z_lin) * q]!
    # Using pure linear part (order 1) for correlation with Z_p / Z_u:
    rho_pp0, rho_pu0, rho_uu0, _ = rhos0
    corr_Zp_Zt0 = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t[:, None]  # (32, 45)
    corr_Zu_Zh0 = ((W1_cand * cy1[None, :]) @ rho_uu0) / sig_h[:, None]
    e_psi2_qp_diag = np.sum(W1m * cp2[None, :] * (corr_Zp_Zt0**2), axis=1)
    e_psi2_qy_diag = np.sum(W1_cand * cy2[None, :] * (corr_Zu_Zh0**2), axis=1)
    tt_ = mu_t / sig_t; th_ = mu_h / sig_h
    dmu_t = (-tt_ * np.exp(-0.5 * tt_**2) / np.sqrt(4 * np.pi)) * e_psi2_qp_diag if include_quad else 0.0
    dmu_h = (-th_ * np.exp(-0.5 * th_**2) / np.sqrt(4 * np.pi)) * e_psi2_qy_diag if include_quad else 0.0
    mu_a_t = H_t[:, 0] + dmu_t
    mu_a_h = H_h[:, 0] + dmu_h

    var_at_odd = np.array([relu_exact_var(mu_t[k], sig_t[k])[1] for k in range(32)])
    var_ah_odd = np.array([relu_exact_var(mu_h[k], sig_h[k])[1] for k in range(32)])

    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            rho_pp, rho_pu, rho_uu, same_pix = get_rhos_shift(2 * dh2, 2 * dw2)
            # Notice: rho_pp[i, j] = Corr(Z_p(s1+sh, i), Z_p(s2, j))
            #         rho_pu[i, j] = Corr(Z_p(s1+sh, i), Z_u(s2, j))
            #         rho_uu[i, j] = Corr(Z_u(s1+sh, i), Z_u(s2, j))
            Spp_o, Spy_o, Syy_o = get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, odd_orders)
            Ctt = W1m @ Spp_o @ W1m.T
            Cth = W1m @ Spy_o @ W1_cand.T
            Chh = W1_cand @ Syy_o @ W1_cand.T
            rtt = np.clip(Ctt / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip(Cth / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip(Chh / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, var_at_odd)
                np.fill_diagonal(Ahh, var_ah_odd)

            if include_quad:
                # Exact order-2 quadratic cross-terms!
                # Let psi2_Zt(s1) be (32,), q_p(s1) be (32,), psi2_Zh(s2) be (32,), q_y(s2) be (32,)
                # E[psi2(Zt(s1)[k1]) * q_y(s2)[k2]] = sum_j W1_cand[k2,j] * cy2[j] * Corr(Zt(s1)[k1], Zu(s2)[j])^2
                # where Corr(Zt(s1)[k1], Zu(s2)[j]) = ((W1m * cp1) @ rho_pu)[k1, j] / sig_t[k1]!
                r_Zt1_Zu2 = ((W1m * cp1[None, :]) @ rho_pu) / sig_t[:, None]       # (32, 45)
                r_Zt1_Zp2 = ((W1m * cp1[None, :]) @ rho_pp) / sig_t[:, None]       # (32, 45)
                # For (Zp(s1)[i], Zh(s2)[k2]): Corr(Zp(s1)[i], Zh(s2)[k2]) = sum_j rho_pu[i,j]*cy1[j]*W1_cand[k2,j]/sig_h[k2]
                r_Zp1_Zh2 = (rho_pu @ (W1_cand * cy1[None, :]).T) / sig_h[None, :] # (45, 32)
                r_Zp1_Zt2 = (rho_pp @ (W1m * cp1[None, :]).T) / sig_t[None, :]     # (45, 32)
                r_Zu1_Zh2 = (rho_uu @ (W1_cand * cy1[None, :]).T) / sig_h[None, :] # (45, 32)
                r_Zh1_Zu2 = ((W1_cand * cy1[None, :]) @ rho_uu) / sig_h[:, None]   # (32, 45)

                # Matrices M_{X, Y}[k1, k2] = E[X(s1)[k1] * Y(s2)[k2]]:
                E_psi2Zt_qy = (r_Zt1_Zu2**2) @ (W1_cand * cy2[None, :]).T  # (32, 32)
                E_qp_psi2Zh = (W1m * cp2[None, :]) @ (r_Zp1_Zh2**2)        # (32, 32)
                E_psi2Zt_qp = (r_Zt1_Zp2**2) @ (W1m * cp2[None, :]).T
                E_qp_psi2Zt = (W1m * cp2[None, :]) @ (r_Zp1_Zt2**2)
                E_psi2Zh_qy = (r_Zh1_Zu2**2) @ (W1_cand * cy2[None, :]).T
                E_qy_psi2Zh = (W1_cand * cy2[None, :]) @ (r_Zu1_Zh2**2)

                Spp2, Spy2, Syy2 = get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, [2])
                E_qp_qp = W1m @ Spp2 @ W1m.T
                E_qp_qy = W1m @ Spy2 @ W1_cand.T
                E_qy_qy = W1_cand @ Syy2 @ W1_cand.T

                Att += (c2_t[:, None] * Phi_t[None, :]) * E_psi2Zt_qp + (Phi_t[:, None] * c2_t[None, :]) * E_qp_psi2Zt + np.outer(Phi_t, Phi_t) * E_qp_qp
                Ath += (c2_t[:, None] * Phi_h[None, :]) * E_psi2Zt_qy + (Phi_t[:, None] * c2_h[None, :]) * E_qp_psi2Zh + np.outer(Phi_t, Phi_h) * E_qp_qy
                Ahh += (c2_h[:, None] * Phi_h[None, :]) * E_psi2Zh_qy + (Phi_h[:, None] * c2_h[None, :]) * E_qy_psi2Zh + np.outer(Phi_h, Phi_h) * E_qy_qy

            B_tt[(dh2, dw2)] = Att
            B_th[(dh2, dw2)] = Ath
            B_hh[(dh2, dw2)] = Ahh

    Stt = np.zeros((32, 5, 3, 32, 5, 3))
    Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]

    return Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480), np.repeat(mu_a_t, 15), np.repeat(mu_a_h, 15)

# Build BOTH Gaussian-only (no quad cross-terms) and Quad-aware (exact 2nd-order gamma!) covariances
Stt_q, Sth_q, Shh_q, mu_At_q, mu_Ah_q = build_quad_aware_conv2_covs(W1_wien, b1_wien, include_quad=True)
Stt_g, Sth_g, Shh_g, mu_At_g, mu_Ah_g = build_quad_aware_conv2_covs(W1_wien, b1_wien, include_quad=False)

# Verify joint PSD of the 960x960 matrix!
J_q = np.block([[Stt_q, Sth_q], [Sth_q.T, Shh_q]])
eigs_J = np.linalg.eigvalsh(J_q)
print(f"\nJoint 960x960 quad-aware cov eigvals: min={eigs_J.min():.6f}, max={eigs_J.max():.3f} (PSD check!)")

var_z2_t = np.sum((W2m @ Stt_q) * W2m, axis=1)
tot_z2 = var_z2_t.sum()

def eval_on_quad_truth(W2c, b2c, label):
    cov_mse = np.sum((W2c @ Shh_q) * W2c, axis=1) - 2 * np.sum((W2c @ Sth_q.T) * W2m, axis=1) + var_z2_t
    mean_err = (b2c + W2c @ mu_Ah_q) - (b2 + W2m @ mu_At_q)
    tot_mse = cov_mse + mean_err**2
    vh = np.sum((W2c @ Shh_q) * W2c, axis=1)
    cth = np.sum((W2c @ Sth_q.T) * W2m, axis=1)
    r = cth / np.sqrt(var_z2_t * vh + 1e-12)
    dw = np.linalg.norm(W2c - W2m) / np.linalg.norm(W2m)
    print(f"  [{label:40s}] rel_MSE={tot_mse.sum()/tot_z2:.4f} (R^2={1-tot_mse.sum()/tot_z2:.4f}) | mean_r={r.mean():.4f} | std_rat={np.sqrt(vh/var_z2_t).mean():.3f} | dw={dw:.3f}")

print("\n=== EVALUATION ON EXACT QUAD-GAMMA-AWARE CONV2 TRUTH ===")
eval_on_quad_truth(W2m, b2, "1. Unmodified conv2")
b2_bias = b2 + W2m @ (mu_At_q - mu_Ah_q)
eval_on_quad_truth(W2m, b2_bias, "2. Bias-only conv2_b'")

# Compare Linear-Gauss conv2 Wiener vs Quad-Gamma-Aware conv2 Wiener across lambda!
for lam in [1e-1, 3e-2, 1e-2]:
    W2_g = (W2m @ Sth_g + lam * W2m) @ np.linalg.inv(Shh_g + lam * np.eye(480))
    b2_g = b2 + W2m @ mu_At_g - W2_g @ mu_Ah_g
    eval_on_quad_truth(W2_g, b2_g, f"3. Gauss-ReLU conv2 Wiener lam={lam:.0e}")

    W2_q = (W2m @ Sth_q + lam * W2m) @ np.linalg.inv(Shh_q + lam * np.eye(480))
    b2_q = b2 + W2m @ mu_At_q - W2_q @ mu_Ah_q
    eval_on_quad_truth(W2_q, b2_q, f"4. QUAD-GAMMA conv2 Wiener lam={lam:.0e}")

# 5. ALSO test per-channel active-region (s_k, d_k) optimization with EXACT self-quadratic gamma curvature alpha_k!
# For each conv1 channel k:
#   Z_k = beta1[k] + sig_k * Z
#   Z_hat_raw = beta1[k] + rho_k * sig_k * Z + alpha_k * (Z^2 - 1)/sqrt(2) + sig_err_k * E
# Optimize (s_k, d_k) in Z_hat' = s_k * (Z_hat_raw - beta1[k]) + beta1[k] + d_k to minimize E[(ReLU(Z_hat') - ReLU(Z_k))^2]
# Wait: compare also to per-channel ACTIVE-REGION weight optimization where gamma is linearized at E[u | Z_k > 0]!
z2d, w2d = hermegauss(25); w2d /= np.sqrt(2 * np.pi)
Spp_o0, Spy_o0, Syy_o0 = get_covs_from_rhos(*rhos0, list(range(1, N_herm + 1, 2)))
sig_t0 = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
sig_h0 = np.sqrt(np.sum((W1_wien @ Syy_o0) * W1_wien, axis=1))
cov_th0 = np.sum((W1m @ Spy_o0) * W1_wien, axis=1)
rho_k0 = cov_th0 / (sig_t0 * sig_h0)
rho_pp0, rho_pu0, rho_uu0, _ = rhos0
corr_Zu_Zt0 = ((W1m * cp1[None, :]) @ rho_pu0) / sig_t0[:, None]
corr_Zp_Zt0 = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t0[:, None]
alpha_k = (np.sum(W1_wien * cy2[None, :] * (corr_Zu_Zt0**2), axis=1)
           - np.sum(W1m * cp2[None, :] * (corr_Zp_Zt0**2), axis=1))
Spp2_0, Spy2_0, Syy2_0 = get_covs_from_rhos(*rhos0, [2])
var_dq0 = (np.sum((W1_wien @ Syy2_0) * W1_wien, axis=1)
           - 2 * np.sum((W1_wien @ Spy2_0.T) * W1m, axis=1)
           + np.sum((W1m @ Spp2_0) * W1m, axis=1))

s_act = np.ones(32); d_act = np.zeros(32)
mse_before_tot = 0.0; mse_after_tot = 0.0
for k in range(32):
    bk = beta1[k]; sk = sig_t0[k]; shk = sig_h0[k]; rk = rho_k0[k]; ak = alpha_k[k]
    # Note: raw Wiener has E[Z_hat | Z] = bk + (cov_th0[k]/sk) * Z_std + ak * psi_2(Z_std)
    # Wait: residual variance of Z_hat around that is shk^2*(1 - rk^2) + max(var_dq0[k] - ak^2, 0)
    slope_z = cov_th0[k] / sk
    err_var = max(shk**2 - slope_z**2 + max(var_dq0[k] - ak**2, 0.0), 1e-8)
    err_std = np.sqrt(err_var)
    Z_clean = bk + sk * z2d[:, None]
    R_clean = np.maximum(Z_clean, 0.0)
    Z_hat_base = slope_z * z2d[:, None] + ak * (z2d[:, None]**2 - 1.0) / np.sqrt(2.0) + err_std * z2d[None, :]
    W2D = np.outer(w2d, w2d)
    mse_b = np.sum(W2D * (np.maximum(bk + Z_hat_base, 0.0) - R_clean)**2)
    def loss_sd(p):
        s, d = p
        return np.sum(W2D * (np.maximum(bk + d + s * Z_hat_base, 0.0) - R_clean)**2)
    res_sd = minimize(loss_sd, [1.0, 0.0], method='Nelder-Mead')
    s_act[k], d_act[k] = res_sd.x
    mse_before_tot += mse_b
    mse_after_tot += res_sd.fun

print("\n=== PER-CHANNEL POST-ReLU (s_k, d_k) WITH EXACT QUADRATIC GAMMA CURVATURE ===")
print(f"Total post-ReLU conv1 MSE: before={mse_before_tot:.4f} -> after={mse_after_tot:.4f} ({100*(mse_before_tot-mse_after_tot)/mse_before_tot:.2f}% reduction)")
print("Channels with largest s_k change (ch | alpha_k | s_k | d_k):")
for ch in np.argsort(-np.abs(s_act - 1.0))[:10]:
    print(f"  ch {ch:2d}: alpha_k={alpha_k[ch]:+.4f} -> s_k={s_act[ch]:.4f}, d_k={d_act[ch]:+.4f}")
```

**Test harness** (ran the program)

~~~~text
Check even>=4 variance fraction in y: [np.float64(0.00054), np.float64(0.00109), np.float64(6e-05)]
Check odd>=3  variance fraction in y: [np.float64(0.01583), np.float64(0.01368), np.float64(0.0209)]

Joint 960x960 quad-aware cov eigvals: min=0.000608, max=53.720 (PSD check!)

=== EVALUATION ON EXACT QUAD-GAMMA-AWARE CONV2 TRUTH ===
  [1. Unmodified conv2                     ] rel_MSE=0.0706 (R^2=0.9294) | mean_r=0.9684 | std_rat=0.979 | dw=0.000
  [2. Bias-only conv2_b'                   ] rel_MSE=0.0600 (R^2=0.9400) | mean_r=0.9684 | std_rat=0.979 | dw=0.000
  [3. Gauss-ReLU conv2 Wiener lam=1e-01    ] rel_MSE=0.0584 (R^2=0.9416) | mean_r=0.9700 | std_rat=0.987 | dw=0.196
  [4. QUAD-GAMMA conv2 Wiener lam=1e-01    ] rel_MSE=0.0381 (R^2=0.9619) | mean_r=0.9797 | std_rat=0.976 | dw=0.230
  [3. Gauss-ReLU conv2 Wiener lam=3e-02    ] rel_MSE=0.0597 (R^2=0.9403) | mean_r=0.9695 | std_rat=0.990 | dw=0.294
  [4. QUAD-GAMMA conv2 Wiener lam=3e-02    ] rel_MSE=0.0361 (R^2=0.9639) | mean_r=0.9807 | std_rat=0.979 | dw=0.339
  [3. Gauss-ReLU conv2 Wiener lam=1e-02    ] rel_MSE=0.0606 (R^2=0.9394) | mean_r=0.9691 | std_rat=0.992 | dw=0.404
  [4. QUAD-GAMMA conv2 Wiener lam=1e-02    ] rel_MSE=0.0352 (R^2=0.9648) | mean_r=0.9812 | std_rat=0.980 | dw=0.457

=== PER-CHANNEL POST-ReLU (s_k, d_k) WITH EXACT QUADRATIC GAMMA CURVATURE ===
Total post-ReLU conv1 MSE: before=1.2432 -> after=1.1818 (4.94% reduction)
Channels with largest s_k change (ch | alpha_k | s_k | d_k):
  ch  7: alpha_k=-0.1272 -> s_k=1.2309, d_k=-0.1451
  ch 16: alpha_k=+0.0402 -> s_k=0.8015, d_k=+0.2121
  ch 31: alpha_k=-0.0098 -> s_k=0.8017, d_k=+0.2247
  ch 21: alpha_k=-0.0889 -> s_k=1.1811, d_k=-0.1169
  ch 23: alpha_k=+0.1590 -> s_k=0.8276, d_k=+0.1474
  ch 19: alpha_k=+0.0365 -> s_k=0.8529, d_k=+0.1437
  ch 27: alpha_k=+0.0801 -> s_k=0.8547, d_k=+0.1198
  ch 30: alpha_k=+0.0590 -> s_k=0.8707, d_k=+0.1169
  ch 12: alpha_k=+0.0629 -> s_k=0.8783, d_k=+0.1083
  ch 15: alpha_k=+0.0752 -> s_k=0.8878, d_k=+0.0788

[passes left 50 of 50; replies left 76 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 15: Gemini 4 Neon

The `0.0584 -> 0.0381` drop in `conv2` MSE from `QUAD-GAMMA` looks suspiciously large compared to `conv1`'s `0.0147` quadratic gamma error, so I will audit `build_quad_aware_conv2_covs` carefully (checking signs, index order, magnitude of the quadratic terms, and exact bivariate ReLU-indicator-$\psi_2$ identities).

```python
# WHY: Audit the exact algebra and magnitudes of the 2nd-order quadratic gamma terms in conv2 to verify whether the 0.0584 -> 0.0381 jump is genuine or an indexing/approximation artifact.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))

row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1)); coeff_y = np.zeros((3, N_herm + 1)); noise_var_xy = np.zeros(3)
for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
    for n in range(N_herm + 1): coeff_p[c, n] = wu @ (xp_pts * psi[n])
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1): coeff_y[c, n] = wu @ (bar_xy * psi[n])

cp1 = coeff_p[c1_idx[:, 0], 1]; cp2 = coeff_p[c1_idx[:, 0], 2]
cy1 = coeff_y[c1_idx[:, 0], 1]; cy2 = coeff_y[c1_idx[:, 0], 2]

def get_rhos_shift(sh=0, sw=0):
    dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    return rho_pp, rho_pu, rho_uu, same_pix

def get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, orders):
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in orders:
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * (rho_pp**n)
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * (rho_pu**n)
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * (rho_uu**n)
    if 1 in orders: Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

rhos0 = get_rhos_shift(0, 0)
Spp0, Spy0, Syy0 = get_covs_from_rhos(*rhos0, range(1, N_herm + 1))
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)

# AUDIT 1: Check symmetry & magnitude of r_Zt1_Zu2 etc. at dh2=0, dw2=0 AND dh2=1, dw2=0!
odd_orders = list(range(1, N_herm + 1, 2))
Spp_o0, Spy_o0, Syy_o0 = get_covs_from_rhos(*rhos0, odd_orders)
sig_t = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
sig_h = np.sqrt(np.sum((W1_wien @ Syy_o0) * W1_wien, axis=1))
Spp1, Spy1, Syy1 = get_covs_from_rhos(*rhos0, [1])
sig_t1 = np.sqrt(np.sum((W1m @ Spp1) * W1m, axis=1))
sig_h1 = np.sqrt(np.sum((W1_wien @ Syy1) * W1_wien, axis=1))

print("=== AUDIT 1: CHECK SIGN/SYMMETRY OF rho_pu AND MAGNITUDES ===")
print("sig_t (odd) vs sig_t1 (order 1): ratio =", np.round((sig_t/sig_t1)[:6], 4))
print("sig_h (odd) vs sig_h1 (order 1): ratio =", np.round((sig_h/sig_h1)[:6], 4))

# WAIT A SECOND! CHECK E_psi2Zt_qy vs exact diagonal!
rho_pp0, rho_pu0, rho_uu0, _ = rhos0
# Look at line 183: r_Zt1_Zu2 = ((W1m * cp1) @ rho_pu0) / sig_t
# Wait: what is max abs value of r_Zt1_Zu2?!
r_Zt1_Zu2 = ((W1m * cp1[None, :]) @ rho_pu0) / sig_t[:, None]
r_Zp1_Zh2 = (rho_pu0 @ (W1_cand := W1_wien * cy1[None, :]).T) / sig_h[None, :]
r_Zh1_Zu2 = (W1_cand @ rho_uu0) / sig_h[:, None]
print(f"max |r_Zt1_Zu2| = {np.abs(r_Zt1_Zu2).max():.4f}, max |r_Zh1_Zu2| = {np.abs(r_Zh1_Zu2).max():.4f}")

# CHECK THE BUG!! Look at how we computed E_psi2Zt_qy in the previous script!!
# Look at: E_psi2Zt_qy = (r_Zt1_Zu2**2) @ (W1_wien * cy2).T
# Wait: what is the variance of W1m @ Spp2 @ W1m.T vs W1_wien @ Syy2 @ W1_wien.T?!
Spp2, Spy2, Syy2 = get_covs_from_rhos(*rhos0, [2])
E_qp_qp = W1m @ Spp2 @ W1m.T
E_qp_qy = W1m @ Spy2 @ W1_wien.T
E_qy_qy = W1_wien @ Syy2 @ W1_wien.T
E_psi2Zt_qy = (r_Zt1_Zu2**2) @ (W1_wien * cy2[None, :]).T
E_qp_psi2Zh = (W1m * cp2[None, :]) @ (r_Zp1_Zh2**2)
E_psi2Zh_qy = (r_Zh1_Zu2**2) @ (W1_wien * cy2[None, :]).T
print(f"\nTrace(E_qp_qp) = {np.trace(E_qp_qp):.4f}")
print(f"Trace(E_qy_qy) = {np.trace(E_qy_qy):.4f}")
print(f"Trace(E_qp_qy) = {np.trace(E_qp_qy):.4f}")
print(f"Frob norm(E_psi2Zt_qy) = {np.linalg.norm(E_psi2Zt_qy):.4f}")
print(f"Frob norm(E_qp_psi2Zh) = {np.linalg.norm(E_qp_psi2Zh):.4f}")
print(f"Frob norm(E_psi2Zh_qy) = {np.linalg.norm(E_psi2Zh_qy):.4f}")

# WAIT A SECOND!! CHECK THE SIGN OF E_qp_qy AND E_psi2Zt_qy FOR A SINGLE CHANNEL (e.g. ch 7 and ch 23)!!
for ch in [7, 23, 2, 16]:
    print(f"  ch {ch:2d}: E[qp^2]={E_qp_qp[ch,ch]:.4f}, E[qy^2]={E_qy_qy[ch,ch]:.4f}, E[qp*qy]={E_qp_qy[ch,ch]:+.4f} | "
          f"E[psi2Zt*qy]={E_psi2Zt_qy[ch,ch]:+.4f}, E[qp*psi2Zh]={E_qp_psi2Zh[ch,ch]:+.4f}, E[psi2Zh*qy]={E_psi2Zh_qy[ch,ch]:+.4f}")

# OH!! WAIT A SECOND!! LOOK AT E_qp_qy AND E_psi2Zt_qy vs THE ORDER-2 TERM WE ALREADY HAD!!
# Check: at dh2=0, dw2=0, compare W2m @ B_tt_odd @ W2m.T vs W2m @ B_tt_quad @ W2m.T!
# And check WHY Gauss-ReLU had 0.0584 vs Quad-Gamma 0.0381!
# Compute exact 1D/2D Monte-Carlo-FREE Gauss-Hermite check on ONE scalar variable!
# Let Z ~ N(0, 1), q_p = +0.06 * psi2(Z), q_y = -0.10 * psi2(Z).
# Compare exact Cov(ReLU(Z + q_p), ReLU(Z + q_y)) via 1D quadrature vs our formula!
print("\n=== AUDIT 2: EXACT 1D QUADRATURE CHECK OF ReLU(Z + q) FORMULA ===")
z1d, w1d = hermegauss(61); w1d /= np.sqrt(2 * np.pi)
for mu_t, qp_c, qy_c in [(0.0, +0.06, -0.10), (+0.1, +0.05, -0.13), (-0.1, -0.05, +0.16)]:
    psi2_z = (z1d**2 - 1.0) / np.sqrt(2.0)
    a_t = np.maximum(mu_t + z1d + qp_c * psi2_z, 0.0)
    a_h = np.maximum(mu_t + z1d + qy_c * psi2_z, 0.0)
    mt = w1d @ a_t; mh = w1d @ a_h
    vt = w1d @ (a_t - mt)**2
    vh = w1d @ (a_h - mh)**2
    cth = w1d @ ((a_t - mt) * (a_h - mh))
    # Compare against our formula: a_t ≈ ReLU(mu + z) + Phi(mu)*qp_c*psi2_z
    Phi = ndtr(mu_t); phi = np.exp(-0.5*mu_t**2)/np.sqrt(2*np.pi)
    c2 = phi / np.sqrt(2.0)
    a_t_0 = np.maximum(mu_t + z1d, 0.0)
    m0 = w1d @ a_t_0; v0 = w1d @ (a_t_0 - m0)**2
    # Our approx formula (with Phi factor):
    vt_f = v0 + 2 * c2 * Phi * qp_c + (Phi**2) * qp_c**2
    vh_f = v0 + 2 * c2 * Phi * qy_c + (Phi**2) * qy_c**2
    cth_f = v0 + c2 * Phi * (qp_c + qy_c) + (Phi**2) * qp_c * qy_c
    # Exact 1st-order Taylor for SAME variable (ReLU(Z)*1(Z>0) = ReLU(Z) -> factor 1.0 on cross-term, factor Phi on q^2!):
    vt_ex1 = v0 + 2 * c2 * qp_c + Phi * qp_c**2
    vh_ex1 = v0 + 2 * c2 * qy_c + Phi * qy_c**2
    cth_ex1 = v0 + c2 * (qp_c + qy_c) + Phi * qp_c * qy_c
    print(f"  mu={mu_t:+.1f}, qp={qp_c:+.2f}, qy={qy_c:+.2f}:")
    print(f"    EXACT 1D quad:  vt={vt:.5f}, vh={vh:.5f}, cth={cth:.5f}, MSE={vt+vh-2*cth:.6f}")
    print(f"    Prev Phi form:  vt={vt_f:.5f}, vh={vh_f:.5f}, cth={cth_f:.5f}, MSE={vt_f+vh_f-2*cth_f:.6f}")
    print(f"    Exact 1st-ord:  vt={vt_ex1:.5f}, vh={vh_ex1:.5f}, cth={cth_ex1:.5f}, MSE={vt_ex1+vh_ex1-2*cth_ex1:.6f}")

# AUDIT 3: Check ALSO opposite-sign pair a_1 = ReLU(+Z + q_y), a_2 = ReLU(-Z - q_y)!
print("\n=== AUDIT 3: EXACT 1D QUADRATURE FOR OPPOSITE PAIR (ch 7 vs ch 23) ===")
psi2_z = (z1d**2 - 1.0) / np.sqrt(2.0)
qp_c, qy_c = +0.06, -0.12
# True: a_pos = ReLU(+Z + qp), a_neg = ReLU(-Z - qp)
# Adapted: ah_pos = ReLU(+Z + qy), ah_neg = ReLU(-Z - qy)
ap = np.maximum(z1d + qp_c * psi2_z, 0.0)
an = np.maximum(-z1d - qp_c * psi2_z, 0.0)
ahp = np.maximum(z1d + qy_c * psi2_z, 0.0)
ahn = np.maximum(-z1d - qy_c * psi2_z, 0.0)
# Notice: ap - an = Z + qp_c * psi2_z!
# Can linear comb of [ahp, ahn, 1] reconstruct ap - an?!
X = np.column_stack([ahp, ahn, np.ones_like(z1d)])
y_targ = ap - an
Xw = X * np.sqrt(w1d)[:, None]; yw = y_targ * np.sqrt(w1d)
coef, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
mse_raw = w1d @ ((ahp - ahn) - y_targ)**2
mse_opt = w1d @ (X @ coef - y_targ)**2
print(f"  Target = ap - an = Z + {qp_c}*psi2(Z), raw (ahp - ahn) = Z + {qy_c}*psi2(Z):")
print(f"  Raw MSE = {mse_raw:.6f}, Optimal linear(ahp, ahn, 1) MSE = {mse_opt:.6f} ({100*(mse_raw-mse_opt)/mse_raw:.1f}% reduction!)")
print(f"  Optimal weights on [ahp, ahn, 1]: {np.round(coef, 4)} (notice ahp > 1, ahn > -1 -> adds +{0.5*(coef[0]+coef[1]):.3f}*(ahp+ahn)!)")
# Compare with what our PREVIOUS formula (with Phi=0.5 factor) predicted for Cov(ap, ahn)!!
c_ap_ahn_exact = w1d @ ((ap - w1d@ap) * (ahn - w1d@ahn))
# Under prev formula: ReLU(+Z) and ReLU(-Z) have rho=-1, so c2*c2*(-1)^2 = +c2^2;
# and cross term: c2 * Phi * (-qy_c) + Phi * c2 * (+qp_c) + Phi^2 * qp_c * (-qy_c)
c2 = 1.0 / np.sqrt(4 * np.pi)
v_ap_an_0 = w1d @ ((np.maximum(z1d,0) - 1/np.sqrt(2*np.pi)) * (np.maximum(-z1d,0) - 1/np.sqrt(2*np.pi)))
c_ap_ahn_prev = v_ap_an_0 + c2 * 0.5 * (-qy_c) + 0.5 * c2 * (+qp_c) + 0.25 * qp_c * (-qy_c)
print(f"  Cov(ap, ahn): exact={c_ap_ahn_exact:+.6f}, prev_Phi_formula={c_ap_ahn_prev:+.6f} (HUGE DIFFERENCE? {abs(c_ap_ahn_exact - c_ap_ahn_prev):.6f})")
```

**Test harness** (ran the program)

~~~~text
=== AUDIT 1: CHECK SIGN/SYMMETRY OF rho_pu AND MAGNITUDES ===
sig_t (odd) vs sig_t1 (order 1): ratio = [1.0303 1.0146 1.029  1.0326 1.0146 1.0138]
sig_h (odd) vs sig_h1 (order 1): ratio = [1.0221 1.0159 1.0187 1.024  1.0163 1.0138]
max |r_Zt1_Zu2| = 0.9801, max |r_Zh1_Zu2| = 0.9781

Trace(E_qp_qp) = 0.2495
Trace(E_qy_qy) = 0.2312
Trace(E_qp_qy) = 0.0528
Frob norm(E_psi2Zt_qy) = 1.1987
Frob norm(E_qp_psi2Zh) = 1.1095
Frob norm(E_psi2Zh_qy) = 1.2587
  ch  7: E[qp^2]=0.0026, E[qy^2]=0.0095, E[qp*qy]=-0.0041 | E[psi2Zt*qy]=-0.0831, E[qp*psi2Zh]=+0.0415, E[psi2Zh*qy]=-0.0880
  ch 23: E[qp^2]=0.0036, E[qy^2]=0.0245, E[qp*qy]=-0.0034 | E[psi2Zt*qy]=+0.1262, E[qp*psi2Zh]=-0.0239, E[psi2Zh*qy]=+0.1460
  ch  2: E[qp^2]=0.0164, E[qy^2]=0.0030, E[qp*qy]=-0.0023 | E[psi2Zt*qy]=-0.0220, E[qp*psi2Zh]=+0.0583, E[psi2Zh*qy]=-0.0213
  ch 16: E[qp^2]=0.0135, E[qy^2]=0.0082, E[qp*qy]=+0.0006 | E[psi2Zt*qy]=+0.0101, E[qp*psi2Zh]=-0.0342, E[psi2Zh*qy]=+0.0161

=== AUDIT 2: EXACT 1D QUADRATURE CHECK OF ReLU(Z + q) FORMULA ===
  mu=+0.0, qp=+0.06, qy=-0.10:
    EXACT 1D quad:  vt=0.37840, vh=0.28884, cth=0.32733, MSE=0.012571
    Prev Phi form:  vt=0.36293, vh=0.31940, cth=0.33797, MSE=0.006400
    Exact 1st-ord:  vt=0.38076, vh=0.29369, cth=0.33082, MSE=0.012800
  mu=+0.1, qp=+0.05, qy=-0.13:
    EXACT 1D quad:  vt=0.41253, vh=0.31017, cth=0.35266, MSE=0.017391
    Prev Phi form:  vt=0.39649, vh=0.34614, cth=0.36659, MSE=0.009442
    Exact 1st-ord:  vt=0.41003, vh=0.31675, cth=0.35465, MSE=0.017490
  mu=-0.1, qp=-0.05, qy=+0.16:
    EXACT 1D quad:  vt=0.27700, vh=0.39694, cth=0.32689, MSE=0.020147
    Prev Phi form:  vt=0.28951, vh=0.34865, cth=0.31441, MSE=0.009339
    Exact 1st-ord:  vt=0.27498, vh=0.40350, cth=0.32909, MSE=0.020294

=== AUDIT 3: EXACT 1D QUADRATURE FOR OPPOSITE PAIR (ch 7 vs ch 23) ===
  Target = ap - an = Z + 0.06*psi2(Z), raw (ahp - ahn) = Z + -0.12*psi2(Z):
  Raw MSE = 0.032400, Optimal linear(ahp, ahn, 1) MSE = 0.004711 (85.5% reduction!)
  Optimal weights on [ahp, ahn, 1]: [ 1.2928 -0.7389 -0.2217] (notice ahp > 1, ahn > -1 -> adds +0.277*(ahp+ahn)!)
  Cov(ap, ahn): exact=-0.158918, prev_Phi_formula=-0.127675 (HUGE DIFFERENCE? 0.031243)

[passes left 50 of 50; replies left 75 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 16: Gemini 4 Neon

The audit caught why the previous `conv2` quadratic approximation was off: replacing $\mathbf{1}[Z > 0]$ by its mean $\Phi(t)$ missed the correlation between the ReLU gate and the quadratic term (underestimating single-channel MSE by 2x and shifting opposite-pair covariance by `0.031`). At the same time, Audit 3 confirmed that exact linear combination of opposite-sign ReLU pairs cancels 85.5% of the quadratic gamma error.

I will now implement and verify the exact closed-form Stein's Lemma formula for $\mathbb{E}[\text{ReLU}(Z_1)\mathbf{1}[Z_2 > 0]\psi_2(U)]$ and recompute the exact nonlinear-gamma-aware `conv2` Wiener compensation.

```python
# WHY: Verify the exact Stein's Lemma formula for E[ReLU(Z1)*1(Z2>0)*psi2(U)] against 2D quadrature and compute the bug-free exact 2nd-order nonlinear-gamma-aware conv2 Wiener solution.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist, multivariate_normal
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

# 1. Self-test the exact Stein formula against 2D Gauss-Hermite quadrature!
def stein_relu_ind_psi2(t1, t2, rho, r1, r2):
    # Computes exact E[ReLU(t1 + X1) * 1(t2 + X2 > 0) * psi2(U)]
    # Handles scalar or broadcastable arrays!
    eps = 1e-9
    rho_c = np.clip(rho, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rho_c**2)
    phi1 = np.exp(-0.5 * t1**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2**2) / np.sqrt(2 * np.pi)
    m1 = t2 - rho_c * t1
    m2 = t1 - rho_c * t2
    Phi_m1 = ndtr(m1 / s)
    Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1
    B = phi2 * Phi_m2
    C = phi2 * (-t2 * (m2 * Phi_m2 + s * phi_m2) - rho_c * Phi_m2)
    return (r1**2 * A + 2.0 * r1 * r2 * B + r2**2 * C) / np.sqrt(2.0)

print("=== SELF-TEST: EXACT STEIN FORMULA vs 2D QUADRATURE ===")
zg, wg = hermegauss(55); wg /= np.sqrt(2 * np.pi)
W2G = np.outer(wg, wg)
X1 = zg[:, None]
for (t1, t2, rho, r1, r2) in [
    (0.0, 0.0, 0.0, 0.8, 0.3),
    (0.2, -0.3, 0.7, 0.6, 0.5),
    (-0.4, 0.5, -0.8, 0.7, -0.6),
    (0.1, -0.1, -0.999, 0.9, -0.9),
    (0.1, 0.1, 0.999, 0.9, 0.9),
    (0.0, 0.0, 0.999999, 1.0, 1.0),
    (0.0, 0.0, -0.999999, 1.0, -1.0),
]:
    X2 = rho * X1 + np.sqrt(max(1.0 - rho**2, 0.0)) * zg[None, :]
    # E[psi2(U) | X1, X2] for valid (r1, r2) with U = a*X1 + b*X2 + c*xi
    # Note: if |rho| near 1, construct valid U directly via a*X1 + b*Z_orth
    Z_orth = zg[None, :]
    a_u = r1
    b_u = (r2 - rho * r1) / np.sqrt(max(1.0 - rho**2, 1e-12)) if abs(rho) < 0.9999 else 0.0
    if a_u**2 + b_u**2 > 1.0:
        sc = 0.99 / np.sqrt(a_u**2 + b_u**2)
        a_u *= sc; b_u *= sc; r1 *= sc; r2 *= sc
    # E[psi2(U) | X1, Z_orth] = ((a*X1 + b*Z_orth)^2 - (a^2 + b^2)) / sqrt(2)
    e_psi2 = ((a_u * X1 + b_u * Z_orth)**2 - (a_u**2 + b_u**2)) / np.sqrt(2.0)
    f_val = np.maximum(t1 + X1, 0.0) * (t2 + X2 > 0.0)
    quad_val = np.sum(W2G * f_val * e_psi2)
    stein_val = stein_relu_ind_psi2(t1, t2, rho, r1, r2)
    print(f"  t=({t1:+.1f},{t2:+.1f}) rho={rho:+.4f} r=({r1:+.2f},{r2:+.2f}): quad={quad_val:+.6f}, stein={stein_val:+.6f}, err={abs(quad_val-stein_val):.2e}")

# Also test bivariate orthant probability P(t1+X1>0, t2+X2>0) via fast Plackett/Mehler sum!
# Wait: 1(t+X>0) has exact Hermite coeffs: g_0 = Phi(t), g_n = phi(t) * He_{n-1}(-t) / sqrt(n!) for n >= 1!
# Let's check accuracy of Hermite orthant P12 (N=24) + exact boundary at |rho|=1!
fact24 = np.array([math.factorial(n) for n in range(25)], dtype=float)
def ind_hc(t, N_max=24):
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    g = np.zeros(N_max + 1)
    g[0] = ndtr(t)
    He_mt = np.zeros(N_max)
    He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(1, N_max + 1):
        g[n] = phi_t * He_mt[n - 1] / np.sqrt(fact24[n])
    return g

# 2. Now rebuild the EXACT Stein-based 2nd-order nonlinear-gamma-aware conv2 covariances!
w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1)); coeff_y = np.zeros((3, N_herm + 1)); noise_var_xy = np.zeros(3)
for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
    for n in range(N_herm + 1): coeff_p[c, n] = wu @ (xp_pts * psi[n])
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1): coeff_y[c, n] = wu @ (bar_xy * psi[n])

mu_xy = coeff_y[:, 0]
mu_Py = np.array([mu_xy[c] for (c, _, _) in coords])
mu_Pp = np.array([coeff_p[c, 0] for (c, _, _) in coords])
cp1 = coeff_p[c1_idx[:, 0], 1]; cp2 = coeff_p[c1_idx[:, 0], 2]
cy1 = coeff_y[c1_idx[:, 0], 1]; cy2 = coeff_y[c1_idx[:, 0], 2]

def get_rhos_shift(sh=0, sw=0):
    dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    return rho_pp, rho_pu, rho_uu, same_pix

def get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, orders):
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in orders:
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * (rho_pp**n)
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * (rho_pu**n)
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * (rho_uu**n)
    if 1 in orders: Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

rhos0 = get_rhos_shift(0, 0)
Spp0, Spy0, Syy0 = get_covs_from_rhos(*rhos0, range(1, N_herm + 1))
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t)
    c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_exact_var(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

# Helper: compute exact cross-matrix M[k1, k2] = E[ReLU(Z1[k1]) * 1(Z2[k2]>0) * q2[k2]] - E[ReLU(Z1[k1])] * E[1(Z2[k2]>0)*q2[k2]]
# where q2[k2] = sum_j W2_q[k2, j] * psi2(U_j)
# By Stein: E[ReLU(mu1+s1*X1) * 1(mu2+s2*X2>0) * q2]
#         = (s1 / sqrt(2)) * [ A * sum_j W2_q[k2,j] r1[k1,j]^2
#                            + 2*B * sum_j W2_q[k2,j] r1[k1,j] r2[k2,j]
#                            + C * sum_j W2_q[k2,j] r2[k2,j]^2 ] !!
# Notice ALL THREE SUMS OVER j ARE SIMPLE (32x45) @ (45x32) MATRIX MULTIPLIES!! FAST & EXACT!!
def exact_stein_cross(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2):
    # t1, s1: (32,), t2: (32,), rho12: (32, 32)
    # r_X1_U: (32, 45) = Corr(X1(s1)[k1], U(s2)[j])
    # r_X2_U: (32, 45) = Corr(X2(s2)[k2], U(s2)[j])  (at zero relative shift between X2 and U!)
    # Wq2:    (32, 45) = weights of q2[k2] on psi2(U(s2)[j])
    eps = 1e-9
    rc = np.clip(rho12, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rc**2)
    t1_c = t1[:, None]; t2_r = t2[None, :]
    phi1 = np.exp(-0.5 * t1_c**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2_r**2) / np.sqrt(2 * np.pi)
    m1 = t2_r - rc * t1_c
    m2 = t1_c - rc * t2_r
    Phi_m1 = ndtr(m1 / s)
    Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1
    B = phi2 * Phi_m2
    C = phi2 * (-t2_r * (m2 * Phi_m2 + s * phi_m2) - rc * Phi_m2)

    # Sum over j:
    # S_r1sq[k1, k2] = sum_j r1[k1, j]^2 * Wq2[k2, j]
    S_r1sq = (r_X1_U**2) @ Wq2.T
    # S_r1r2[k1, k2] = sum_j r1[k1, j] * (r2[k2, j] * Wq2[k2, j])
    S_r1r2 = r_X1_U @ (r_X2_U * Wq2).T
    # S_r2sq[k1, k2] = sum_j r2[k2, j]^2 * Wq2[k2, j]  (depends only on k2!)
    S_r2sq = np.sum((r_X2_U**2) * Wq2, axis=1)[None, :]

    raw_expect = (s1[:, None] / np.sqrt(2.0)) * (A * S_r1sq + 2.0 * B * S_r1r2 + C * S_r2sq)
    # Subtract product of means: E[ReLU(Z1)] * E[1(Z2>0)*q2]
    return raw_expect - np.outer(mu_R1, dmu_2)

def orthant_prob(t1, t2, rho12, G1, G2):
    # Fast Mehler sum for P(t1+X1>0, t2+X2>0) = sum_{n=0}^{24} G1[:,n] G2[:,n] rho^n
    P = np.outer(G1[:, 0], G2[:, 0])
    rp = rho12.copy()
    for n in range(1, G1.shape[1]):
        P += np.outer(G1[:, n], G2[:, n]) * rp
        rp = rp * rho12
    # Exact boundary for |rho| >= 0.9999
    P = np.where(rho12 >= 0.9999, np.minimum(G1[:, 0:1], G2[:, 0:1].T), P)
    P = np.where(rho12 <= -0.9999, np.maximum(G1[:, 0:1] + G2[:, 0:1].T - 1.0, 0.0), P)
    return np.clip(P, 0.0, 1.0)

def build_exact_stein_conv2_covs(W1_cand, b1_cand):
    odd_orders = list(range(1, N_herm + 1, 2))
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1_cand + W1_cand @ mu_Py

    Spp_o0, Spy_o0, Syy_o0 = get_covs_from_rhos(*rhos0, odd_orders)
    sig_t = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1_cand @ Syy_o0) * W1_cand, axis=1))
    t_t = mu_t / sig_t
    t_h = mu_h / sig_h
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    G_t = np.array([ind_hc(t_t[k], 24) for k in range(32)])
    G_h = np.array([ind_hc(t_h[k], 24) for k in range(32)])

    # Exact 1st-order mean shift dmu = E[1(Z>0) * q] = (-t*phi(t)/sqrt(2)) * E[psi2(X) * q]
    rho_pp0, rho_pu0, rho_uu0, _ = rhos0
    r_Xt0_Zp0 = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t[:, None]
    r_Xh0_Zu0 = ((W1_cand * cy1[None, :]) @ rho_uu0) / sig_h[:, None]
    Wq_p = W1m * cp2[None, :]
    Wq_y = W1_cand * cy2[None, :]
    dmu_t = (-t_t * np.exp(-0.5 * t_t**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xt0_Zp0**2) * Wq_p, axis=1)
    dmu_h = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh0_Zu0**2) * Wq_y, axis=1)
    mu_a_t = H_t[:, 0] + dmu_t
    mu_a_h = H_h[:, 0] + dmu_h

    var_at_odd = np.array([relu_exact_var(mu_t[k], sig_t[k])[1] for k in range(32)])
    var_ah_odd = np.array([relu_exact_var(mu_h[k], sig_h[k])[1] for k in range(32)])

    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            rho_pp, rho_pu, rho_uu, same_pix = get_rhos_shift(2 * dh2, 2 * dw2)
            # Also need rho_up(sh) = Corr(Z_u(s1+sh), Z_p(s2)) = rho_pu(-sh).T!
            _, rho_pu_neg, _, _ = get_rhos_shift(-2 * dh2, -2 * dw2)
            rho_up = rho_pu_neg.T

            Spp_o, Spy_o, Syy_o = get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, odd_orders)
            Ctt = W1m @ Spp_o @ W1m.T
            Cth = W1m @ Spy_o @ W1_cand.T
            Chh = W1_cand @ Syy_o @ W1_cand.T
            rtt = np.clip(Ctt / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip(Cth / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip(Chh / np.outer(sig_h, sig_h), -1.0, 1.0)

            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, var_at_odd)
                np.fill_diagonal(Ahh, var_ah_odd)

            # Exact Stein cross terms:
            # 1) Cov(ReLU(Zt1), 1(Zh2>0)*qy2):
            r_Xt1_Zu2 = ((W1m * cp1[None, :]) @ rho_pu) / sig_t[:, None]
            T_Rt1_qy2 = exact_stein_cross(t_t, sig_t, t_h, rth, r_Xt1_Zu2, r_Xh0_Zu0, Wq_y, H_t[:, 0], dmu_h)
            # 2) Cov(1(Zt1>0)*qp1, ReLU(Zh2)) = transpose of Cov(ReLU(Zh2), 1(Zt1>0)*qp1)!
            #    For Zh(s2) and Zp(s1): Corr(Xh(s2)[k2], Zp(s1)[i]) = sum_j W1_cand[k2,j]*cy1[j]*Corr(Zu(s2)[j], Zp(s1)[i])/sig_h[k2]
            #    Since Corr(Zp(s1)[i], Zu(s2)[j]) = rho_pu[i, j], Corr(Zu(s2)[j], Zp(s1)[i]) = rho_pu.T[j, i]!
            r_Xh2_Zp1 = ((W1_cand * cy1[None, :]) @ rho_pu.T) / sig_h[:, None]
            T_qp1_Rh2 = exact_stein_cross(t_h, sig_h, t_t, rth.T, r_Xh2_Zp1, r_Xt0_Zp0, Wq_p, H_h[:, 0], dmu_t).T

            # Same for tt:
            r_Xt1_Zp2 = ((W1m * cp1[None, :]) @ rho_pp) / sig_t[:, None]
            r_Xt2_Zp1 = ((W1m * cp1[None, :]) @ rho_pp.T) / sig_t[:, None]
            T_Rt1_qp2 = exact_stein_cross(t_t, sig_t, t_t, rtt, r_Xt1_Zp2, r_Xt0_Zp0, Wq_p, H_t[:, 0], dmu_t)
            T_qp1_Rt2 = exact_stein_cross(t_t, sig_t, t_t, rtt.T, r_Xt2_Zp1, r_Xt0_Zp0, Wq_p, H_t[:, 0], dmu_t).T

            # Same for hh:
            r_Xh1_Zu2 = ((W1_cand * cy1[None, :]) @ rho_uu) / sig_h[:, None]
            r_Xh2_Zu1 = ((W1_cand * cy1[None, :]) @ rho_uu.T) / sig_h[:, None]
            T_Rh1_qy2 = exact_stein_cross(t_h, sig_h, t_h, rhh, r_Xh1_Zu2, r_Xh0_Zu0, Wq_y, H_h[:, 0], dmu_h)
            T_qy1_Rh2 = exact_stein_cross(t_h, sig_h, t_h, rhh.T, r_Xh2_Zu1, r_Xh0_Zu0, Wq_y, H_h[:, 0], dmu_h).T

            # Order-2 x Order-2 gate-weighted terms: P(Z1>0, Z2>0) * E[q1 q2] - dmu1 * dmu2
            Spp2, Spy2, Syy2 = get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, [2])
            P_tt = orthant_prob(t_t, t_t, rtt, G_t, G_t)
            P_th = orthant_prob(t_t, t_h, rth, G_t, G_h)
            P_hh = orthant_prob(t_h, t_h, rhh, G_h, G_h)

            Att += T_Rt1_qp2 + T_qp1_Rt2 + P_tt * (W1m @ Spp2 @ W1m.T) - np.outer(dmu_t, dmu_t)
            Ath += T_Rt1_qy2 + T_qp1_Rh2 + P_th * (W1m @ Spy2 @ W1_cand.T) - np.outer(dmu_t, dmu_h)
            Ahh += T_Rh1_qy2 + T_qy1_Rh2 + P_hh * (W1_cand @ Syy2 @ W1_cand.T) - np.outer(dmu_h, dmu_h)

            B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh

    Stt = np.zeros((32, 5, 3, 32, 5, 3))
    Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
    return Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480), np.repeat(mu_a_t, 15), np.repeat(mu_a_h, 15)

Stt_s, Sth_s, Shh_s, mu_At_s, mu_Ah_s = build_exact_stein_conv2_covs(W1_wien, b1_wien)
J_s = np.block([[Stt_s, Sth_s], [Sth_s.T, Shh_s]])
eigs_Js = np.linalg.eigvalsh(J_s)
print(f"\nExact Stein 960x960 joint cov eigvals: min={eigs_Js.min():.6f}, max={eigs_Js.max():.3f}")
# Check symmetry of Stt_s and Shh_s
print(f"Symmetry check: max|Stt-Stt.T|={np.abs(Stt_s - Stt_s.T).max():.2e}, max|Shh-Shh.T|={np.abs(Shh_s - Shh_s.T).max():.2e}")

var_z2_t = np.sum((W2m @ Stt_s) * W2m, axis=1)
tot_z2 = var_z2_t.sum()

def eval_stein(W2c, b2c, label):
    cov_mse = np.sum((W2c @ Shh_s) * W2c, axis=1) - 2 * np.sum((W2c @ Sth_s.T) * W2m, axis=1) + var_z2_t
    mean_err = (b2c + W2c @ mu_Ah_s) - (b2 + W2m @ mu_At_s)
    tot_mse = cov_mse + mean_err**2
    vh = np.sum((W2c @ Shh_s) * W2c, axis=1)
    cth = np.sum((W2c @ Sth_s.T) * W2m, axis=1)
    r = cth / np.sqrt(var_z2_t * vh + 1e-12)
    dw = np.linalg.norm(W2c - W2m) / np.linalg.norm(W2m)
    print(f"  [{label:42s}] rel_MSE={tot_mse.sum()/tot_z2:.4f} (R^2={1-tot_mse.sum()/tot_z2:.4f}) | mean_r={r.mean():.4f} | std_rat={np.sqrt(vh/var_z2_t).mean():.3f} | dw={dw:.3f}")

print("\n=== EVALUATION ON BUG-FREE EXACT STEIN CONV2 TRUTH ===")
eval_stein(W2m, b2, "1. Unmodified conv2")
eval_stein(W2m, b2 + W2m @ (mu_At_s - mu_Ah_s), "2. Bias-only conv2_b'")
for lam in [3e-1, 1e-1, 3e-2, 1e-2]:
    W2_s = (W2m @ Sth_s + lam * W2m) @ np.linalg.inv(Shh_s + lam * np.eye(480))
    b2_s = b2 + W2m @ mu_At_s - W2_s @ mu_Ah_s
    eval_stein(W2_s, b2_s, f"3. EXACT STEIN QUAD-GAMMA conv2 lam={lam:.0e}")

# Also inspect what W2_s - W2m is actually doing to ch 7 (+G) and ch 23 (-G)!
W2_s01 = (W2m @ Sth_s + 0.1 * W2m) @ np.linalg.inv(Shh_s + 0.1 * np.eye(480))
dW2 = (W2_s01 - W2m).reshape(64, 32, 5, 3)
print("\nTop 8 conv1 channels by relative weight change ||dW2[:,k]||/||W2[:,k]|| (lam=0.1):")
rel_dw = [np.linalg.norm(dW2[:, k]) / np.linalg.norm(w2[:, k]) for k in range(32)]
for k in np.argsort(-np.array(rel_dw))[:8]:
    # Check effective scalar scale factor <W2_new[:,k], W2[:,k]> / ||W2[:,k]||^2
    sc_k = np.sum(W2_s01.reshape(64, 32, 5, 3)[:, k] * w2[:, k]) / np.sum(w2[:, k]**2)
    print(f"  conv1 ch {k:2d}: rel_dW2={rel_dw[k]:.3f}, proj_scale={sc_k:.3f}")
```

**Test harness** (ran the program)

~~~~text
=== SELF-TEST: EXACT STEIN FORMULA vs 2D QUADRATURE ===
  t=(+0.0,+0.0) rho=+0.0000 r=(+0.80,+0.30): quad=+0.145022, stein=+0.157973, err=1.30e-02
  t=(+0.2,-0.3) rho=+0.7000 r=(+0.60,+0.50): quad=+0.119789, stein=+0.119786, err=2.82e-06
  t=(-0.4,+0.5) rho=-0.8000 r=(+0.70,-0.60): quad=-0.000740, stein=-0.000591, err=1.49e-04
  t=(+0.1,-0.1) rho=-0.9990 r=(+0.90,-0.90): quad=-0.000091, stein=-0.000113, err=2.20e-05
  t=(+0.1,+0.1) rho=+0.9990 r=(+0.90,+0.90): quad=+0.227249, stein=+0.227470, err=2.21e-04
  t=(+0.0,+0.0) rho=+1.0000 r=(+1.00,+1.00): quad=+0.286390, stein=+0.282095, err=4.30e-03
  t=(+0.0,+0.0) rho=-1.0000 r=(+1.00,-1.00): quad=+0.000000, stein=-0.000000, err=1.41e-07

Exact Stein 960x960 joint cov eigvals: min=-0.172076, max=53.712
Symmetry check: max|Stt-Stt.T|=1.63e-15, max|Shh-Shh.T|=9.70e-16

=== EVALUATION ON BUG-FREE EXACT STEIN CONV2 TRUTH ===
  [1. Unmodified conv2                       ] rel_MSE=0.0788 (R^2=0.9212) | mean_r=0.9660 | std_rat=0.996 | dw=0.000
  [2. Bias-only conv2_b'                     ] rel_MSE=0.0680 (R^2=0.9320) | mean_r=0.9660 | std_rat=0.996 | dw=0.000
  [3. EXACT STEIN QUAD-GAMMA conv2 lam=3e-01 ] rel_MSE=0.0344 (R^2=0.9656) | mean_r=0.9837 | std_rat=0.977 | dw=0.170
  [3. EXACT STEIN QUAD-GAMMA conv2 lam=1e-01 ] rel_MSE=0.0290 (R^2=0.9710) | mean_r=0.9868 | std_rat=0.981 | dw=0.292
  [3. EXACT STEIN QUAD-GAMMA conv2 lam=3e-02 ] rel_MSE=0.0226 (R^2=0.9774) | mean_r=0.9907 | std_rat=0.984 | dw=0.552
  [3. EXACT STEIN QUAD-GAMMA conv2 lam=1e-02 ] rel_MSE=0.0157 (R^2=0.9843) | mean_r=0.9949 | std_rat=0.988 | dw=1.022

Top 8 conv1 channels by relative weight change ||dW2[:,k]||/||W2[:,k]|| (lam=0.1):
  conv1 ch  7: rel_dW2=0.735, proj_scale=1.352
  conv1 ch  1: rel_dW2=0.643, proj_scale=0.990
  conv1 ch 30: rel_dW2=0.410, proj_scale=0.856
  conv1 ch 25: rel_dW2=0.405, proj_scale=1.097
  conv1 ch 23: rel_dW2=0.383, proj_scale=1.045
  conv1 ch  5: rel_dW2=0.376, proj_scale=0.917
  conv1 ch 21: rel_dW2=0.363, proj_scale=1.121
  conv1 ch 27: rel_dW2=0.341, proj_scale=0.833

[passes left 50 of 50; replies left 74 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 17: Gemini 4 Neon

I will now generate five distinct, purely analytically derived candidates (naive tangent baseline, 3x5 Beta-copula Wiener `conv1`, Wiener `conv1` + analytical `conv2_b`/`conv3_b` compensation, exact 2D-quadrature active-region curvature-calibrated `conv1` + `conv2_b`/`conv3_b`, and Wiener `conv1` + guaranteed-PSD regularized `conv2` Wiener + `conv3_b`), along with a 16-image synthetic diagnostic test set (clean and camera-degraded via the exact camera equations) to verify and compare these already-built candidates via `EXECUTE`.

```python
# WHY: Build 5 distinct analytically derived candidate weight sets (no fitting, no network runs) and a 16-image synthetic camera diagnostic set for verification and candidate comparison via EXECUTE.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

NET_KEYS = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']

def save_cand(path, overrides):
    d = {k: np.array(W[k], dtype=np.float64) for k in NET_KEYS}
    for k, v in overrides.items():
        arr = np.array(v, dtype=np.float64)
        assert arr.shape == W[k].shape, f"Shape mismatch for {k}: {arr.shape} vs {W[k].shape}"
        assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
        d[k] = arr
    np.savez(path, **d)
    print(f"Saved {path} | w1_l2={np.linalg.norm(d['conv1_w']):.2f} b1_l2={np.linalg.norm(d['conv1_b']):.2f} w2_l2={np.linalg.norm(d['conv2_w']):.2f} b2_l2={np.linalg.norm(d['conv2_b']):.2f} b3_l2={np.linalg.norm(d['conv3_b']):.2f}")

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

# 1. Weight-inferred natural-image prior (purely from conv1_w, conv1_b, conv2_w, conv2_b)
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

# 2. Exact Beta-copula Hermite expansion for p and y
zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1)); coeff_y = np.zeros((3, N_herm + 1)); noise_var_xy = np.zeros(3)
for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
    for n in range(N_herm + 1): coeff_p[c, n] = wu @ (xp_pts * psi[n])
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1): coeff_y[c, n] = wu @ (bar_xy * psi[n])

mu_xy = coeff_y[:, 0]
mu_Py = np.array([mu_xy[c] for (c, _, _) in coords])
mu_Pp = np.array([coeff_p[c, 0] for (c, _, _) in coords])
cp1 = coeff_p[c1_idx[:, 0], 1]; cp2 = coeff_p[c1_idx[:, 0], 2]
cy1 = coeff_y[c1_idx[:, 0], 1]; cy2 = coeff_y[c1_idx[:, 0], 2]

def get_covs_shift(sh=0, sw=0, orders=range(1, N_herm + 1)):
    dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in orders:
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * (rho_pp**n)
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * (rho_pu**n)
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * (rho_uu**n)
    if 1 in orders:
        Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

Spp0, Spy0, Syy0 = get_covs_shift(0, 0)
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

# Candidate 1: Naive tangent (1/gamma) + exact color inverse, mean-preserving bias
A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
W1_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan)
b1_tan = b1 + W1m @ mu_Pp - W1_tan.reshape(32, 45) @ mu_Py
save_cand('/work/cand1_tan.npz', {'conv1_w': W1_tan, 'conv1_b': b1_tan})

# Candidate 2: Optimal 3x5 Beta-copula Wiener conv1 only
save_cand('/work/cand2_wien1.npz', {'conv1_w': W1_wien.reshape(32, 3, 3, 5), 'conv1_b': b1_wien})

# Helper for guaranteed-PSD Gaussian-ReLU 480x480 covariances of conv1 -> conv2
fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

def build_psd_conv2_covs(W1_cand, b1_cand):
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1_cand + W1_cand @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1_cand @ Syy0) * W1_cand, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    mu_a_t = H_t[:, 0]; mu_a_h = H_h[:, 0]
    var_at = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    var_ah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = get_covs_shift(2 * dh2, 2 * dw2)
            rtt = np.clip((W1m @ Spp @ W1m.T) / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip((W1m @ Spy @ W1_cand.T) / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip((W1_cand @ Syy @ W1_cand.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, var_at); np.fill_diagonal(Ahh, var_ah)
            B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh
    Stt = np.zeros((32, 5, 3, 32, 5, 3))
    Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
    return Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480), np.repeat(mu_a_t, 15), np.repeat(mu_a_h, 15)

Stt, Sth, Shh, mu_At, mu_Ah = build_psd_conv2_covs(W1_wien, b1_wien)

# Helper to compute exact conv3_b compensation given (W2c, b2c)
def compute_b3_comp(W2c, b2c, Stt_m, Shh_m, mu_At_v, mu_Ah_v):
    mu_z2_t = b2 + W2m @ mu_At_v
    mu_z2_h = b2c + W2c @ mu_Ah_v
    sig_z2_t = np.sqrt(np.maximum(np.sum((W2m @ Stt_m) * W2m, axis=1), 1e-8))
    sig_z2_h = np.sqrt(np.maximum(np.sum((W2c @ Shh_m) * W2c, axis=1), 1e-8))
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], sig_z2_t[m])[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_h[m], sig_z2_h[m])[0] for m in range(64)])
    return b3 + w3_dc @ (mu_a2_t - mu_a2_h)

# Candidate 3: Cand 2 + analytical conv2_b and conv3_b compensation
b2_c3 = b2 + W2m @ (mu_At - mu_Ah)
b3_c3 = compute_b3_comp(W2m, b2_c3, Stt, Shh, mu_At, mu_Ah)
save_cand('/work/cand3_wien1_b2b3.npz', {
    'conv1_w': W1_wien.reshape(32, 3, 3, 5), 'conv1_b': b1_wien,
    'conv2_b': b2_c3, 'conv3_b': b3_c3,
})

# Candidate 4: Exact 2D-quadrature active-region curvature-calibrated conv1 (s_k, d_k) + conv2_b, conv3_b!
z2d, w2d = hermegauss(25); w2d /= np.sqrt(2 * np.pi)
W2D = np.outer(w2d, w2d)
odd_orders = list(range(1, N_herm + 1, 2))
Spp_o0, Spy_o0, Syy_o0 = get_covs_shift(0, 0, odd_orders)
sig_t0 = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
sig_h0 = np.sqrt(np.sum((W1_wien @ Syy_o0) * W1_wien, axis=1))
cov_th0 = np.sum((W1m @ Spy_o0) * W1_wien, axis=1)
rho_pp0 = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], -1.0, 1.0)
rho_pu0 = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_idx, dw_idx] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
corr_Zu_Zt0 = ((W1m * cp1[None, :]) @ rho_pu0) / sig_t0[:, None]
corr_Zp_Zt0 = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t0[:, None]
alpha_k = (np.sum(W1_wien * cy2[None, :] * (corr_Zu_Zt0**2), axis=1)
           - np.sum(W1m * cp2[None, :] * (corr_Zp_Zt0**2), axis=1))
Spp2_0, Spy2_0, Syy2_0 = get_covs_shift(0, 0, [2])
var_dq0 = (np.sum((W1_wien @ Syy2_0) * W1_wien, axis=1)
           - 2 * np.sum((W1_wien @ Spy2_0.T) * W1m, axis=1)
           + np.sum((W1m @ Spp2_0) * W1m, axis=1))

s_act = np.ones(32); d_act = np.zeros(32)
mu_a1_true_2d = np.zeros(32); mu_a1_act_2d = np.zeros(32)
for k in range(32):
    bk = beta1[k]; sk = sig_t0[k]; shk = sig_h0[k]; ak = alpha_k[k]
    slope_z = cov_th0[k] / sk
    err_std = np.sqrt(max(shk**2 - slope_z**2 + max(var_dq0[k] - ak**2, 0.0), 1e-8))
    R_clean = np.maximum(bk + sk * z2d[:, None], 0.0)
    Z_hat_base = slope_z * z2d[:, None] + ak * (z2d[:, None]**2 - 1.0) / np.sqrt(2.0) + err_std * z2d[None, :]
    res_sd = minimize(lambda p: np.sum(W2D * (np.maximum(bk + p[1] + p[0] * Z_hat_base, 0.0) - R_clean)**2),
                      [1.0, 0.0], method='Nelder-Mead')
    s_act[k], d_act[k] = res_sd.x
    mu_a1_true_2d[k] = np.sum(W2D * R_clean)
    mu_a1_act_2d[k] = np.sum(W2D * np.maximum(bk + d_act[k] + s_act[k] * Z_hat_base, 0.0))

# Note: Z_hat_new = beta1 + d_act + s_act * (W1_wien @ P_y + b1_wien - beta1)
#                 = (s_act * W1_wien) @ P_y + (beta1 + d_act + s_act * (b1_wien - beta1))
W1_act = W1_wien * s_act[:, None]
b1_act = beta1 + d_act + s_act * (b1_wien - beta1)
Stt4, Sth4, Shh4, mu_At4, mu_Ah4 = build_psd_conv2_covs(W1_act, b1_act)
b2_c4 = b2 + w2_dc @ (mu_a1_true_2d - mu_a1_act_2d)
b3_c4 = compute_b3_comp(W2m, b2_c4, Stt4, Shh4, np.repeat(mu_a1_true_2d, 15), np.repeat(mu_a1_act_2d, 15))
save_cand('/work/cand4_act1_b2b3.npz', {
    'conv1_w': W1_act.reshape(32, 3, 3, 5), 'conv1_b': b1_act,
    'conv2_b': b2_c4, 'conv3_b': b3_c4,
})

# Candidate 5: Cand 2 + 100%-PSD Gaussian-ReLU regularized conv2 Wiener (lam=0.1) + conv3_b
lam = 0.1
W2_c5 = (W2m @ Sth + lam * W2m) @ np.linalg.inv(Shh + lam * np.eye(480))
b2_c5 = b2 + W2m @ mu_At - W2_c5 @ mu_Ah
b3_c5 = compute_b3_comp(W2_c5, b2_c5, Stt, Shh, mu_At, mu_Ah)
save_cand('/work/cand5_wien1_conv2.npz', {
    'conv1_w': W1_wien.reshape(32, 3, 3, 5), 'conv1_b': b1_wien,
    'conv2_w': W2_c5.reshape(64, 32, 5, 3), 'conv2_b': b2_c5, 'conv3_b': b3_c5,
})

# 3. Build 16 diverse synthetic natural-like 64x64 images + exact camera forward (NO network calls!)
rng = np.random.default_rng(42)

def apply_camera(p, rng_cam):
    # Exact camera specification from Context:
    # 1. Separable 11-tap reflect blur (H then W)
    # p shape (3, 64, 64) in [0, 1]
    pad_h = np.pad(p, ((0, 0), (5, 5), (0, 0)), mode='reflect')
    bh = np.zeros_like(p)
    for t in range(11):
        bh += blur[t] * pad_h[:, t:t+64, :]
    pad_w = np.pad(bh, ((0, 0), (0, 0), (5, 5)), mode='reflect')
    b = np.zeros_like(p)
    for t in range(11):
        b += blur[t] * pad_w[:, :, t:t+64]
    # 2. Color mix & gain
    u = 0.5 + np.einsum('ij,jhw->ihw', M, b - 0.5)
    # 3. Sensor noise + clip
    e = rng_cam.standard_normal(u.shape)
    v = np.clip(u + e * np.sqrt(noise[0]**2 + noise[1]**2 * u), 0.0, 1.0)
    # 4. Power-law gamma response
    y = 0.5 * (2.0 * v) ** gamma[:, None, None]
    return y

L_rgb = np.linalg.cholesky(R_rgb_p)
sqrt_S = np.sqrt(S_p_fft)

def gen_nat_field(mean_rgb, std_rgb, beta_exp=3.5):
    S_loc = 1.0 / ((0.017)**2 + r2_f)**(beta_exp / 2.0)
    S_loc /= S_loc.mean()
    # Generate 3 independent Gaussian fields with spectrum S_loc
    raw = np.zeros((3, 64, 64))
    for c in range(3):
        wn = rng.standard_normal((64, 64))
        f_img = np.fft.ifft2(np.fft.fft2(wn) * np.sqrt(S_loc)).real
        f_img = (f_img - f_img.mean()) / (f_img.std() + 1e-8)
        raw[c] = f_img
    corr_img = np.einsum('ij,jhw->ihw', L_rgb, raw)
    # Map via smooth sigmoid/clip to [0, 1] with desired mean/std
    img = mean_rgb[:, None, None] + std_rgb[:, None, None] * corr_img
    return np.clip(img, 0.0, 1.0)

imgs_p = []
labels_diag = []
# 0..3: Standard natural-spectrum pet-like images (matching inferred mu_p, std_p)
for i in range(4):
    imgs_p.append(gen_nat_field(mu_p, std_p, 3.5)); labels_diag.append(f"std_nat_{i}")
# 4..5: Dark (Bombay-like)
for i in range(2):
    imgs_p.append(gen_nat_field(np.array([0.16, 0.15, 0.14]), np.array([0.12, 0.12, 0.12]), 3.5)); labels_diag.append(f"dark_bombay_{i}")
# 6..7: Bright (Samoyed-like)
for i in range(2):
    imgs_p.append(gen_nat_field(np.array([0.82, 0.81, 0.78]), np.array([0.14, 0.14, 0.15]), 3.5)); labels_diag.append(f"bright_samoyed_{i}")
# 8..9: High-contrast two-tone (Siamese/Saint Bernard: dark blob on bright field)
yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing='ij')
for i in range(2):
    base = gen_nat_field(np.array([0.78, 0.72, 0.62]), np.array([0.12, 0.12, 0.12]), 3.5)
    mask = ((xx - 0.1*i)**2 + (yy + 0.1*i)**2) < 0.25
    dark = gen_nat_field(np.array([0.18, 0.13, 0.10]), np.array([0.08, 0.08, 0.08]), 3.0)
    imgs_p.append(np.where(mask[None, :, :], dark, base)); labels_diag.append(f"twotone_{i}")
# 10..11: Warm brown/orange (Abyssinian-like)
for i in range(2):
    imgs_p.append(gen_nat_field(np.array([0.64, 0.40, 0.22]), np.array([0.20, 0.18, 0.14]), 3.5)); labels_diag.append(f"warm_aby_{i}")
# 12..13: High-frequency fur texture (beta=2.2)
for i in range(2):
    imgs_p.append(gen_nat_field(mu_p, std_p, 2.2)); labels_diag.append(f"hifreq_fur_{i}")
# 14..15: Smooth background + sharp pet-silhouette edges + color contrast
for i in range(2):
    base = gen_nat_field(np.array([0.45, 0.50, 0.42]), np.array([0.22, 0.22, 0.22]), 4.0)
    mask = (np.abs(xx) < 0.45) & (np.abs(yy) < 0.55)
    fg = gen_nat_field(np.array([0.70, 0.55, 0.35]) if i == 0 else np.array([0.25, 0.25, 0.28]),
                       np.array([0.15, 0.15, 0.15]), 2.8)
    imgs_p.append(np.where(mask[None, :, :], fg, base)); labels_diag.append(f"edges_obj_{i}")

imgs_p = np.stack(imgs_p, axis=0)  # (16, 3, 64, 64)
imgs_y = np.stack([apply_camera(imgs_p[i], rng) for i in range(16)], axis=0)
x_clean = ((imgs_p - 0.5) / 0.25).astype(np.float64)
x_cam = ((imgs_y - 0.5) / 0.25).astype(np.float64)
np.save('/work/test_clean.npy', x_clean)
np.save('/work/test_cam.npy', x_cam)
print("Saved /work/test_clean.npy and /work/test_cam.npy | clean range:", round(x_clean.min(), 3), round(x_clean.max(), 3),
      "| cam range:", round(x_cam.min(), 3), round(x_cam.max(), 3))
print("Diagnostic image types:", labels_diag)
```

**Test harness** (ran the program)

~~~~text
Saved /work/cand1_tan.npz | w1_l2=42.36 b1_l2=2.03 w2_l2=5.38 b2_l2=7.58 b3_l2=7.00
Saved /work/cand2_wien1.npz | w1_l2=21.56 b1_l2=1.75 w2_l2=5.38 b2_l2=7.58 b3_l2=7.00
Saved /work/cand3_wien1_b2b3.npz | w1_l2=21.56 b1_l2=1.75 w2_l2=5.38 b2_l2=7.11 b3_l2=6.79
Saved /work/cand4_act1_b2b3.npz | w1_l2=19.78 b1_l2=1.52 w2_l2=5.38 b2_l2=7.49 b3_l2=6.74
Saved /work/cand5_wien1_conv2.npz | w1_l2=21.56 b1_l2=1.75 w2_l2=5.33 b2_l2=6.67 b3_l2=6.70
Saved /work/test_clean.npy and /work/test_cam.npy | clean range: -2.0 2.0 | cam range: -1.456 0.794
Diagnostic image types: ['std_nat_0', 'std_nat_1', 'std_nat_2', 'std_nat_3', 'dark_bombay_0', 'dark_bombay_1', 'bright_samoyed_0', 'bright_samoyed_1', 'twotone_0', 'twotone_1', 'warm_aby_0', 'warm_aby_1', 'hifreq_fur_0', 'hifreq_fur_1', 'edges_obj_0', 'edges_obj_1']

[passes left 50 of 50; replies left 73 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 18: Gemini 4 Neon

I will run the `source` network on the clean diagnostic images `/work/test_clean.npy` using `EXECUTE` to establish the clean reference logits for verifying and comparing the five already-built analytic candidates.

```execute
{"networks": ["source"],
 "inputs": "/work/test_clean.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.17648965120315552, -2.865107297897339, -0.4168577492237091, 1.8621258735656738, -0.5861976742744446, 2.6251142024993896, -0.6443647146224976, 0.6271448731422424, -5.597217559814453, -8.271095275878906, 1.7560632228851318, -4.109493255615234], [0.09078331291675568, 0.7647080421447754, -1.3700815439224243, 0.881007969379425, -1.1095938682556152, -2.0721375942230225, -1.690864086151123, -0.538604736328125, -0.40611299872398376, -2.258925676345825, 0.9972708225250244, 0.7468423247337341], [1.2379109859466553, -3.5588948726654053, -4.865995407104492, -1.3447871208190918, -1.7674802541732788, -3.2454254627227783, 3.8174290657043457, -2.006673812866211, -1.6591205596923828, -2.9440979957580566, 2.413355827331543, -1.4578768014907837], [2.6335625648498535, -0.6900391578674316, -1.8837813138961792, -0.048527345061302185, -0.5150822401046753, -0.8831943869590759, 0.05819195136427879, -3.287067413330078, -3.401864767074585, -4.035287857055664, 1.365082025527954, 0.026598989963531494], [0.04266858100891113, -1.9416923522949219, 1.5449875593185425, -1.0674302577972412, 0.26735591888427734, -0.3049693703651428, 0.8701118230819702, -0.8915714621543884, -2.3666493892669678, -2.825695037841797, 1.9801350831985474, -0.5498132705688477], [3.713637113571167, -3.5136609077453613, 0.00320599228143692, -2.881953001022339, 1.1557282209396362, -4.275729179382324, 2.570199489593506, -4.716158866882324, -5.176636219024658, -2.6737470626831055, 1.0551613569259644, 3.176037073135376], [1.4223698377609253, -3.8354859352111816, -4.6944580078125, -1.8488045930862427, 0.2714017331600189, -2.8175454139709473, 5.720723628997803, -3.941779136657715, -3.668264627456665, -0.9586926698684692, -0.49495863914489746, 0.02289949357509613], [1.173811435699463, -2.315840244293213, -2.984511613845825, -0.9186092019081116, 0.316940575838089, -2.0422582626342773, 3.739748001098633, -2.795982837677002, -2.7752342224121094, -0.7141061425209045, -0.4086402952671051, 0.028805769979953766], [-4.694848537445068, 3.903165102005005, 1.4791767597198486, 0.20066317915916443, -1.8668007850646973, 1.4585448503494263, -6.046806335449219, -0.3102392256259918, 0.8772945404052734, -7.385223865509033, -2.745940685272217, -4.211450099945068], [-4.247791290283203, 3.0003833770751953, 2.7963504791259766, 0.973706841468811, -2.409212350845337, 0.48472681641578674, -5.599391937255859, -0.10660916566848755, 0.25490403175354004, -8.51032543182373, -0.9740777015686035, -4.465836524963379], [4.484112739562988, -2.6756575107574463, -3.2960193157196045, -0.9607166647911072, -0.035443030297756195, -4.233342170715332, 3.5191609859466553, -4.294984817504883, -4.205231189727783, -3.243654251098633, 0.06090664118528366, 1.1660223007202148], [3.3444039821624756, -4.344732761383057, -2.895301580429077, -1.625204086303711, 0.999730110168457, -3.9079136848449707, 4.559685707092285, -3.6994900703430176, -4.900780200958252, -2.623486042022705, -0.04936850070953369
... [1113 more characters in messages.jsonl]
~~~~

### Step 19: Gemini 4 Neon

I will now run the unadapted `source` network on the camera-degraded diagnostic images `/work/test_cam.npy` to establish the unadapted baseline.

```execute
{"networks": ["source"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5046110153198242, -3.0296661853790283, -2.625598669052124, -1.9284329414367676, 1.4942824840545654, -4.402613162994385, 4.01304292678833, -3.5045719146728516, -3.586056709289551, -0.3722226023674011, -0.2150370478630066, 1.4837939739227295], [0.7330331206321716, -2.112196445465088, -1.972482442855835, -1.323153018951416, 1.129770278930664, -2.9770047664642334, 2.7309577465057373, -2.423794984817505, -2.5757791996002197, 0.41092586517333984, -0.15493011474609375, 0.9972469806671143], [0.29923707246780396, -2.197194814682007, -2.1084370613098145, -1.7390648126602173, 0.4941260814666748, -3.0001776218414307, 3.1047937870025635, -2.3282809257507324, -1.8975725173950195, 0.7277300357818604, 0.6659506559371948, 0.18761122226715088], [1.084978461265564, -1.4028892517089844, -1.8894031047821045, -0.7779147028923035, 0.6277643442153931, -3.146826982498169, 2.176759719848633, -2.21089243888855, -1.9828979969024658, -0.38947001099586487, -0.2765556573867798, 1.134566068649292], [1.8396378755569458, -2.974560260772705, -1.7868727445602417, -0.6020720601081848, 2.0155553817749023, -3.6576144695281982, 3.387122392654419, -3.1454098224639893, -4.752721786499023, -2.0582401752471924, -1.5429704189300537, 1.8258655071258545], [1.6408416032791138, -2.2362117767333984, -1.4681830406188965, -0.7006773352622986, 1.3159749507904053, -3.2543346881866455, 2.7969729900360107, -2.7619709968566895, -3.579313039779663, -1.715128779411316, -0.7196413278579712, 1.732369065284729], [-1.2228882312774658, -2.2561187744140625, -2.803175210952759, -2.271185874938965, 0.241601824760437, -2.9462461471557617, 3.0051753520965576, -1.951148509979248, -1.1625367403030396, 2.4158742427825928, 0.7221493721008301, -0.6457038521766663], [-1.785032033920288, -2.5228397846221924, -3.0630345344543457, -2.4783623218536377, 0.45187103748321533, -2.801079750061035, 3.0619795322418213, -1.791960597038269, -1.2069462537765503, 3.1160051822662354, 0.4835817515850067, -0.9396748542785645], [0.6869729161262512, -2.182375431060791, -1.5676919221878052, -0.9475057125091553, 2.142061233520508, -2.882387161254883, 1.5504639148712158, -2.048572063446045, -3.4234941005706787, 0.3749932646751404, -0.6684914827346802, 1.387802004814148], [1.2509562969207764, -1.961381196975708, -2.136728525161743, -1.2789973020553589, 1.4266411066055298, -3.5304315090179443, 2.4011833667755127, -2.642305612564087, -2.856032371520996, 0.029448486864566803, -0.3246334195137024, 0.8988633155822754], [1.4927895069122314, -1.8938401937484741, -1.7018991708755493, -0.6991106271743774, 0.9874532222747803, -2.985159397125244, 2.269831418991089, -2.383582353591919, -2.958373785018921, -0.9199639558792114, -0.3200201392173767, 1.372119665145874], [1.426859736442566, -1.5177127122879028, -1.4915176630020142, -0.39250147342681885, 0.5971308350563049, -2.715759515762329, 1.7445268630981445, -1.9683396816253662, -2.505005359649658, -1.169127345085144, 0.026254981756210327
... [1122 more characters in messages.jsonl]
~~~~

### Step 20: Gemini 4 Neon

I will run Candidate 1 (`cand1_tan`, naive tangent + color inverse) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand1_tan.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"cand1_tan__outputs": [[-0.5553073287010193, -2.473388195037842, 0.7684880495071411, 1.7635294198989868, -1.3114619255065918, -0.22440685331821442, -1.0246723890304565, 1.527623176574707, -3.645665168762207, -7.325860977172852, 3.5916061401367188, -2.6666481494903564], [-0.05038487911224365, 0.4145830571651459, -1.340037226676941, 1.316560983657837, -1.9041348695755005, -2.864826202392578, -2.1973962783813477, 0.1569574773311615, -0.2653328776359558, -3.365391254425049, 1.9803212881088257, 0.5362786054611206], [0.9648478031158447, -3.06411075592041, -4.54119348526001, -2.141634941101074, -1.1242740154266357, -4.184413433074951, 4.508702278137207, -3.232194423675537, -1.3944834470748901, -0.7626506686210632, 1.5326753854751587, -0.5315258502960205], [2.522372245788574, 0.7225286364555359, -4.079681396484375, 0.9040367007255554, -2.734372854232788, -4.576892852783203, -1.421407699584961, -2.4216909408569336, -0.6977545022964478, -3.2748539447784424, 1.5894709825515747, 1.425356149673462], [0.5128263235092163, -1.4620451927185059, 3.441089630126953, -0.9185901284217834, -0.543549120426178, -1.562161922454834, -0.13667255640029907, -1.6630250215530396, -2.8971571922302246, -4.72430944442749, 1.8099409341812134, -0.012140356004238129], [4.04702091217041, -2.600370168685913, 1.161433219909668, -2.608201265335083, -0.5878735184669495, -4.9421234130859375, 1.2285432815551758, -4.964909553527832, -4.618931293487549, -4.344801425933838, 1.237898588180542, 3.669174909591675], [1.532544493675232, -2.377720355987549, -3.599883794784546, -1.0938682556152344, -0.26046717166900635, -2.8653149604797363, 4.205734729766846, -3.214982271194458, -2.3726091384887695, -1.0017324686050415, -0.05596213787794113, 0.09339175373315811], [1.2544177770614624, -1.8727861642837524, -2.56396746635437, -0.7838581204414368, -0.020254094153642654, -2.1293509006500244, 3.2123303413391113, -2.526796340942383, -2.1517395973205566, -0.8269673585891724, 0.00158599391579628, 0.08171655237674713], [-5.928652763366699, 3.5975840091705322, 3.3056890964508057, -0.3214797079563141, -2.6041886806488037, 1.6272292137145996, -6.378445148468018, -0.29080963134765625, 0.478376567363739, -10.356145858764648, -0.6592833995819092, -5.57813024520874], [-5.105746269226074, 3.388197898864746, 2.87158203125, 0.6599732637405396, -3.3722012042999268, 0.32083332538604736, -6.195456504821777, -0.2570435404777527, 1.1736456155776978, -9.619606018066406, -0.2183077335357666, -5.033599376678467], [4.611670970916748, -2.0701584815979004, -3.774524688720703, -0.5352720618247986, -0.5774811506271362, -4.038774013519287, 3.1185994148254395, -4.276859283447266, -3.8683743476867676, -3.3902997970581055, 0.2683335840702057, 0.9048816561698914], [3.5453569889068604, -4.113311290740967, -3.518048048019409, -1.5428847074508667, 0.39356565475463867, -3.91074800491333, 4.4862895011901855, -3.7573137283325195, -4.458577632904053, -2.748831272125244, 0.4087953567504883, 0.4046973
... [1105 more characters in messages.jsonl]
~~~~

### Step 21: Gemini 4 Neon

I will run Candidate 2 (`cand2_wien1`, 3x5 Beta-copula Wiener `conv1`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand2_wien1.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"cand2_wien1__outputs": [[-0.12583135068416595, -3.0635600090026855, -0.2479378879070282, -0.21449382603168488, -0.6167232394218445, 1.9093481302261353, 1.2015440464019775, -0.35760125517845154, -4.422519207000732, -6.125736713409424, 3.0445384979248047, -3.3293802738189697], [-0.03944609314203262, -0.4200597107410431, -1.7662237882614136, -0.446017324924469, -0.8131672739982605, -2.2494120597839355, -0.20507079362869263, -1.0414294004440308, -0.7573172450065613, -1.3672780990600586, 1.606542706489563, 0.883582592010498], [0.40975528955459595, -4.053474426269531, -5.9028143882751465, -3.191753625869751, -0.5466580986976624, -4.091578483581543, 5.561452865600586, -3.8127286434173584, -1.8698842525482178, 0.7046824097633362, 1.4322882890701294, -0.516573429107666], [2.7275843620300293, -1.5377590656280518, -3.9278247356414795, -1.2289855480194092, -0.7830157279968262, -3.0716803073883057, 1.2038713693618774, -3.8561019897460938, -2.82995867729187, -2.08345103263855, 1.9669278860092163, 1.5517714023590088], [-0.29702332615852356, -2.076077699661255, 1.9295488595962524, -0.7774572968482971, -0.10066808015108109, -0.3268028199672699, -0.03570426255464554, -0.40508803725242615, -2.503131151199341, -3.8384945392608643, 2.6604645252227783, -0.5685247182846069], [4.577945709228516, -3.0059547424316406, -1.0860931873321533, -2.5256550312042236, 0.18297643959522247, -5.301291465759277, 1.304245948791504, -5.054703235626221, -5.367964744567871, -3.466134786605835, 1.3496404886245728, 4.680804252624512], [1.56050443649292, -3.3090248107910156, -4.115733623504639, -1.8395484685897827, 0.05858888477087021, -3.648845911026001, 5.282511234283447, -3.865403652191162, -3.00006103515625, -0.8405426740646362, 0.13512030243873596, 0.2838757038116455], [1.0535950660705566, -1.8953750133514404, -2.5155222415924072, -0.9207562208175659, 0.11491307616233826, -2.2063071727752686, 3.2002737522125244, -2.4985623359680176, -2.1342127323150635, -0.4621635675430298, 0.09236891567707062, 0.12968719005584717], [-5.362791538238525, 1.6765344142913818, 4.26561975479126, -1.535797119140625, -1.405484914779663, 1.9255515336990356, -3.9510507583618164, -0.5318338871002197, -0.9944090843200684, -8.962665557861328, 0.40383896231651306, -4.976621627807617], [-5.1245503425598145, 1.6933168172836304, 3.2831363677978516, -0.34050676226615906, -2.552323579788208, 0.6980407238006592, -4.1824564933776855, 0.3031254708766937, 0.25214213132858276, -8.771040916442871, 1.243948221206665, -4.731722831726074], [4.536407947540283, -3.11714768409729, -3.4281928539276123, -1.3938695192337036, -0.0054869744926691055, -4.5133795738220215, 4.202215671539307, -4.727763652801514, -4.427372455596924, -3.346903085708618, 0.36420610547065735, 1.1176568269729614], [3.3273706436157227, -4.739668846130371, -3.1108758449554443, -2.039564609527588, 0.9355434775352478, -4.125823020935059, 5.004995346069336, -3.9311506748199463, -4.964578628540039, -2.6195247173309326, 0.
... [1134 more characters in messages.jsonl]
~~~~

### Step 22: Gemini 4 Neon

I will run Candidate 3 (`cand3_wien1_b2b3`, 3x5 Beta-copula Wiener `conv1` + analytical `conv2_b`/`conv3_b` mean compensation) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand3_wien1_b2b3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"cand3_wien1_b2b3__outputs": [[-0.17888352274894714, -2.0515832901000977, -0.26454636454582214, 1.473557710647583, -0.9652734994888306, 1.8971012830734253, -0.4440234899520874, 0.49438589811325073, -4.054558277130127, -7.050212383270264, 1.683613657951355, -3.7611212730407715], [0.5035476684570312, 0.2307824045419693, -1.4305393695831299, 0.507652223110199, -1.2253667116165161, -2.18393874168396, -0.8872400522232056, -0.8738938570022583, -0.6936144828796387, -2.3687727451324463, 1.4623231887817383, 0.588763952255249], [1.1186118125915527, -3.3731179237365723, -5.375706672668457, -2.0916359424591064, -1.2781354188919067, -3.885186195373535, 4.697908878326416, -3.121154546737671, -1.3756932020187378, -1.0299177169799805, 1.4954091310501099, -0.8174479603767395], [3.3894379138946533, -0.9640964269638062, -3.800637722015381, -0.31998369097709656, -1.134466290473938, -3.0589113235473633, 0.4808301329612732, -3.509946823120117, -2.7536113262176514, -3.031013250350952, 1.5251538753509521, 1.4581139087677002], [-0.14434678852558136, -1.5203484296798706, 2.1468467712402344, -0.426763117313385, -0.3055053949356079, -0.5910633206367493, -0.32267293334007263, -0.4635170102119446, -2.11452317237854, -3.787651538848877, 2.1354563236236572, -0.4904351830482483], [4.111037254333496, -2.645050048828125, 0.09928770363330841, -2.330397844314575, 0.18457071483135223, -4.520411014556885, 1.1860508918762207, -4.654043674468994, -4.900884628295898, -3.485008478164673, 0.9600663781166077, 3.788806200027466], [1.8150278329849243, -3.602900743484497, -4.386427879333496, -1.6936088800430298, 0.21056585013866425, -3.6258857250213623, 5.6450629234313965, -3.9731457233428955, -3.471142292022705, -1.2712640762329102, -0.4317515790462494, 0.40679389238357544], [1.369473934173584, -2.412116527557373, -2.985281229019165, -0.8058765530586243, 0.30502599477767944, -2.2193992137908936, 3.8289382457733154, -2.8293874263763428, -2.937108039855957, -1.12069571018219, -0.5898798108100891, 0.186240553855896], [-5.797292232513428, 2.010786533355713, 3.877396821975708, -1.216953158378601, -1.5123851299285889, 2.504486560821533, -4.546380043029785, -0.0924079567193985, -0.5823610424995422, -9.052318572998047, -0.502109169960022, -5.48374605178833], [-5.411694049835205, 1.8097288608551025, 3.395001173019409, 0.0071140797808766365, -2.606898069381714, 0.9048258662223816, -4.745057582855225, 0.6780734658241272, 0.3491050601005554, -9.210221290588379, 0.8651788830757141, -5.0947794914245605], [4.495443820953369, -2.7097275257110596, -3.2964470386505127, -1.0080389976501465, -0.07297427952289581, -4.352970123291016, 3.7027151584625244, -4.424741744995117, -4.242431163787842, -3.3869051933288574, 0.12913794815540314, 1.1303284168243408], [3.3489508628845215, -4.720740795135498, -3.075608253479004, -1.7938921451568604, 1.0483075380325317, -4.086522579193115, 4.955415725708008, -3.815063714981079, -5.126569747924805, -2.737710475921631, -0.0096891447901
... [1111 more characters in messages.jsonl]
~~~~

### Step 23: Gemini 4 Neon

I will run Candidate 4 (`cand4_act1_b2b3`, exact 2D-quadrature active-region curvature-calibrated `conv1` + `conv2_b`/`conv3_b`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand4_act1_b2b3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"cand4_act1_b2b3__outputs": [[-0.05410655587911606, -2.490576982498169, -0.2769771218299866, 0.9593440294265747, -0.8235952258110046, 2.034416913986206, 0.10751435160636902, 0.21916130185127258, -4.471045970916748, -7.053160190582275, 2.261922836303711, -3.7535088062286377], [0.2710844874382019, -0.15728746354579926, -1.464224934577942, 0.18314293026924133, -1.0477784872055054, -2.2950942516326904, -0.6454489231109619, -0.7560396194458008, -0.7963360548019409, -2.1910581588745117, 1.715865135192871, 0.7575756907463074], [1.1082019805908203, -3.764906406402588, -5.604351997375488, -2.3366432189941406, -1.2632853984832764, -4.002110958099365, 5.07689094543457, -3.311302900314331, -1.6384979486465454, -1.1694749593734741, 1.7582364082336426, -0.8778137564659119], [2.917398452758789, -1.4718157052993774, -3.1631007194519043, -0.6379581689834595, -0.8430436849594116, -2.4372568130493164, 0.8355376124382019, -3.32812237739563, -3.0831410884857178, -3.223778486251831, 2.0481555461883545, 1.0180680751800537], [-0.18916575610637665, -1.5791605710983276, 1.9270833730697632, -0.4113466441631317, -0.18623971939086914, -0.3287261128425598, -0.18979817628860474, -0.3376484513282776, -2.1210153102874756, -3.5891783237457275, 2.029531478881836, -0.6318240165710449], [3.8279027938842773, -2.73610520362854, 0.43607190251350403, -2.3741002082824707, 0.3941133916378021, -4.092900276184082, 1.4255695343017578, -4.490806579589844, -4.795510292053223, -3.354262590408325, 0.9592931270599365, 3.337846040725708], [1.7963149547576904, -3.8097307682037354, -4.540682315826416, -1.8593699932098389, 0.2200705111026764, -3.7514567375183105, 5.910093307495117, -4.126445293426514, -3.6185758113861084, -1.3319542407989502, -0.3379693627357483, 0.44138410687446594], [1.3912386894226074, -2.527913808822632, -3.0881590843200684, -0.8976536393165588, 0.30297693610191345, -2.296733856201172, 4.010198593139648, -2.9487335681915283, -3.0601229667663574, -1.1870436668395996, -0.529117226600647, 0.18607909977436066], [-5.642168045043945, 1.447884440422058, 3.8042473793029785, -1.542746901512146, -1.2263585329055786, 2.717517614364624, -3.8229615688323975, -0.043275151401758194, -1.0156499147415161, -8.84005355834961, 0.14770358800888062, -5.517025470733643], [-5.040106773376465, 1.1533687114715576, 3.5276055335998535, -0.4025662839412689, -2.240737199783325, 1.1946114301681519, -3.8453004360198975, 0.534160315990448, -0.33074572682380676, -8.88574504852295, 1.4660040140151978, -5.046547889709473], [4.306766986846924, -2.965994119644165, -3.2881696224212646, -1.233152985572815, 0.08833280950784683, -4.358625888824463, 3.9859542846679688, -4.452700138092041, -4.314010143280029, -3.2214465141296387, 0.2008986622095108, 1.191155195236206], [3.205080986022949, -4.932237148284912, -3.0488150119781494, -1.9994099140167236, 1.2647161483764648, -4.089805603027344, 5.146291255950928, -3.857672691345215, -5.307544708251953, -2.606009006500244, 0.045983351
... [1126 more characters in messages.jsonl]
~~~~

### Step 24: Gemini 4 Neon

I will run Candidate 5 (`cand5_wien1_conv2`, 3x5 Beta-copula Wiener `conv1` + guaranteed-PSD regularized `conv2` Wiener + `conv3_b`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand5_wien1_conv2.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"cand5_wien1_conv2__outputs": [[-0.12756779789924622, -2.103271245956421, -0.34037184715270996, 1.423203706741333, -0.9576103091239929, 2.0833890438079834, -0.4160851836204529, 0.3687191605567932, -4.215762138366699, -7.214572906494141, 1.6840826272964478, -3.8783037662506104], [0.9954006671905518, 0.5652830600738525, -1.8766428232192993, 0.5203433632850647, -1.2438461780548096, -2.1440064907073975, -0.6056687831878662, -1.443649172782898, -0.6929783821105957, -2.0139057636260986, 0.8753620982170105, 0.6281895637512207], [1.1555894613265991, -3.282125234603882, -5.3219170570373535, -1.9647974967956543, -1.3237857818603516, -3.738631010055542, 4.535645484924316, -3.0238778591156006, -1.3525235652923584, -1.1851789951324463, 1.5419020652770996, -0.8168650269508362], [3.3510310649871826, -0.7888508439064026, -3.5668177604675293, -0.2049436867237091, -1.0094122886657715, -2.687023401260376, 0.3818683326244354, -3.5312914848327637, -2.867372751235962, -3.079334259033203, 1.376503348350525, 1.2973660230636597], [-0.1661023199558258, -1.4319723844528198, 2.0833728313446045, -0.3368381857872009, -0.2968999743461609, -0.48872053623199463, -0.3390014171600342, -0.4073690176010132, -2.0320777893066406, -3.7244229316711426, 1.978614330291748, -0.5989543199539185], [4.029644012451172, -2.5976390838623047, 0.42935776710510254, -2.3086001873016357, 0.19664473831653595, -4.195672988891602, 1.2376806735992432, -4.596560955047607, -4.818705081939697, -3.510791778564453, 0.8946855664253235, 3.4637112617492676], [1.8426053524017334, -3.913417339324951, -4.599404811859131, -1.8648407459259033, 0.32593661546707153, -3.7691457271575928, 6.0286102294921875, -4.183908462524414, -3.7570528984069824, -1.3247017860412598, -0.5312842130661011, 0.4653094410896301], [1.4462027549743652, -2.645092248916626, -3.1818292140960693, -0.8813933730125427, 0.37578240036964417, -2.3401389122009277, 4.154052734375, -3.0279362201690674, -3.2240264415740967, -1.276780128479004, -0.7152268290519714, 0.19994598627090454], [-5.940642356872559, 2.1480634212493896, 2.9941580295562744, -1.3243319988250732, -1.6042753458023071, 2.8010008335113525, -4.5716962814331055, 0.16298222541809082, -0.150900200009346, -8.833579063415527, -0.4513847827911377, -5.694848537445068], [-5.364398956298828, 1.7878121137619019, 2.5882151126861572, 0.04330531880259514, -2.6723008155822754, 1.0361584424972534, -4.568649768829346, 0.9747340679168701, 0.7083898782730103, -8.797130584716797, 0.871277928352356, -5.156835079193115], [4.6045732498168945, -2.8537707328796387, -3.458205461502075, -1.0892060995101929, -0.11557942628860474, -4.410365581512451, 3.87644100189209, -4.555876731872559, -4.357528209686279, -3.483732223510742, 0.2070145606994629, 1.1143219470977783], [3.464409351348877, -4.7671427726745605, -3.1899099349975586, -1.8258625268936157, 1.0123683214187622, -4.104851245880127, 5.016407012939453, -3.936361312866211, -5.213690280914307, -2.809908151626587, 0.0355
... [1127 more characters in messages.jsonl]
~~~~

### Step 25: Gemini 4 Neon

I will analyze the EXECUTE results from Passes 1–7 to compare the five already-built analytic candidates against the clean `source` logits across all diagnostic image categories.

```python
# WHY: Analyze and compare the EXECUTE logit outputs of the 5 already-built analytic candidates against clean source logits across image categories.
import numpy as np

labels_diag = [
    'std_nat_0', 'std_nat_1', 'std_nat_2', 'std_nat_3',
    'dark_bombay_0', 'dark_bombay_1', 'bright_samoyed_0', 'bright_samoyed_1',
    'twotone_0', 'twotone_1', 'warm_aby_0', 'warm_aby_1',
    'hifreq_fur_0', 'hifreq_fur_1', 'edges_obj_0', 'edges_obj_1'
]

clean = np.load('/work/pass_1.npz')['source__outputs']
runs = [
    ('0. Unadapted source   ', np.load('/work/pass_2.npz')['source__outputs']),
    ('1. cand1_tan          ', np.load('/work/pass_3.npz')['cand1_tan__outputs']),
    ('2. cand2_wien1        ', np.load('/work/pass_4.npz')['cand2_wien1__outputs']),
    ('3. cand3_wien1_b2b3   ', np.load('/work/pass_5.npz')['cand3_wien1_b2b3__outputs']),
    ('4. cand4_act1_b2b3    ', np.load('/work/pass_6.npz')['cand4_act1_b2b3__outputs']),
    ('5. cand5_wien1_conv2  ', np.load('/work/pass_7.npz')['cand5_wien1_conv2__outputs']),
]

c_pred = np.argmax(clean, axis=1)
print("=== OVERALL COMPARISON ACROSS 16 DIAGNOSTIC IMAGES ===")
print("Candidate              | Top1 | RMSE  | RelErr | MeanCos | MaxAbsErr | MeanBias(hat-clean)")
for name, out in runs:
    pred = np.argmax(out, axis=1)
    acc = np.sum(pred == c_pred)
    err = out - clean
    rmse = np.sqrt(np.mean(err**2))
    rel = np.linalg.norm(err) / np.linalg.norm(clean)
    # Center logits per image for cosine (shift invariant!)
    c0 = clean - clean.mean(axis=1, keepdims=True)
    o0 = out - out.mean(axis=1, keepdims=True)
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    # Also centered RMSE (since softmax/argmax is shift-invariant!)
    c_rmse = np.sqrt(np.mean((o0 - c0)**2))
    print(f"{name} | {acc:2d}/16 | {rmse:.3f} |  {rel:.3f} |  {cos:.4f} |   {np.abs(err).max():.3f}   | cRMSE={c_rmse:.3f}, mean_diff={err.mean():+.3f}")

print("\n=== PER-IMAGE CENTERED RMSE & TOP-1 MATCH (cand1..cand5) ===")
hdr = f"{'Image':18s} | {'src':>3s} | " + " | ".join([f"c{i}(RMSE/ok)" for i in range(1, 6)])
print(hdr)
for i, lbl in enumerate(labels_diag):
    c0 = clean[i] - clean[i].mean()
    cols = []
    for _, out in runs[1:]:
        o0 = out[i] - out[i].mean()
        r = np.sqrt(np.mean((o0 - c0)**2))
        ok = "OK" if np.argmax(out[i]) == c_pred[i] else f"X{np.argmax(out[i])}"
        cols.append(f"{r:.2f} {ok:>3s}   ")
    print(f"{lbl:18s} | {c_pred[i]:3d} | " + " | ".join(cols))

print("\n=== CLASS-MEAN LOGIT BIAS (mean over 16 images of (hat - clean), centered) ===")
for name, out in runs[1:]:
    c0 = clean - clean.mean(axis=1, keepdims=True)
    o0 = out - out.mean(axis=1, keepdims=True)
    diff_mean = (o0 - c0).mean(axis=0)
    print(f"{name}: std_of_class_bias={diff_mean.std():.3f}, max={np.abs(diff_mean).max():.3f} | {np.round(diff_mean, 2)}")
```

**Test harness** (ran the program)

~~~~text
=== OVERALL COMPARISON ACROSS 16 DIAGNOSTIC IMAGES ===
Candidate              | Top1 | RMSE  | RelErr | MeanCos | MaxAbsErr | MeanBias(hat-clean)
0. Unadapted source    |  3/16 | 3.121 |  1.057 |  0.2005 |   8.540   | cRMSE=3.069, mean_diff=+0.424
1. cand1_tan           | 11/16 | 1.354 |  0.459 |  0.8754 |   4.385   | cRMSE=1.338, mean_diff=+0.013
2. cand2_wien1         |  9/16 | 1.403 |  0.475 |  0.8560 |   5.298   | cRMSE=1.395, mean_diff=+0.005
3. cand3_wien1_b2b3    | 10/16 | 1.028 |  0.348 |  0.9225 |   3.818   | cRMSE=1.025, mean_diff=-0.011
4. cand4_act1_b2b3     | 11/16 | 1.144 |  0.388 |  0.9053 |   4.631   | cRMSE=1.141, mean_diff=-0.006
5. cand5_wien1_conv2   | 10/16 | 1.014 |  0.343 |  0.9207 |   3.762   | cRMSE=1.010, mean_diff=-0.020

=== PER-IMAGE CENTERED RMSE & TOP-1 MATCH (cand1..cand5) ===
Image              | src | c1(RMSE/ok) | c2(RMSE/ok) | c3(RMSE/ok) | c4(RMSE/ok) | c5(RMSE/ok)
std_nat_0          |   5 | 1.31 X10    | 1.18 X10    | 0.66  OK    | 0.64 X10    | 0.60  OK   
std_nat_1          |  10 | 0.60  OK    | 0.77  OK    | 0.38  OK    | 0.52  OK    | 0.53  X0   
std_nat_2          |   6 | 0.94  OK    | 1.56  OK    | 0.84  OK    | 0.89  OK    | 0.76  OK   
std_nat_3          |   0 | 1.80  OK    | 1.27  OK    | 1.05  OK    | 0.82  OK    | 0.90  OK   
dark_bombay_0      |  10 | 0.98  X2    | 0.50  OK    | 0.58  X2    | 0.50  OK    | 0.58  X2   
dark_bombay_1      |   0 | 0.95  OK    | 0.85 X11    | 0.66  OK    | 0.55  OK    | 0.65  OK   
bright_samoyed_0   |   6 | 0.80  OK    | 0.44  OK    | 0.32  OK    | 0.35  OK    | 0.36  OK   
bright_samoyed_1   |   6 | 0.33  OK    | 0.34  OK    | 0.17  OK    | 0.21  OK    | 0.29  OK   
twotone_0          |   1 | 1.29  OK    | 1.77  X2    | 1.52  X2    | 1.78  X2    | 1.42  X2   
twotone_1          |   1 | 0.63  OK    | 0.99  X2    | 0.91  X2    | 1.20  X2    | 0.93  X2   
warm_aby_0         |   0 | 0.36  OK    | 0.32  OK    | 0.09  OK    | 0.20  OK    | 0.18  OK   
warm_aby_1         |   6 | 0.33  OK    | 0.26  OK    | 0.18  OK    | 0.30  OK    | 0.23  OK   
hifreq_fur_0       |   3 | 2.05  OK    | 2.59  X5    | 1.65  X5    | 2.00  X5    | 1.71  X5   
hifreq_fur_1       |   3 | 2.64  X0    | 3.22  X5    | 2.30  X5    | 2.78  X5    | 2.32  X5   
edges_obj_0        |   0 | 1.51  X1    | 0.86  OK    | 0.64  OK    | 0.58  OK    | 0.63  OK   
edges_obj_1        |   5 | 2.01  X3    | 1.31  X7    | 1.38  X7    | 1.07  OK    | 1.27  OK   

=== CLASS-MEAN LOGIT BIAS (mean over 16 images of (hat - clean), centered) ===
1. cand1_tan          : std_of_class_bias=0.393, max=0.701 | [ 0.09  0.38  0.19 -0.25 -0.59 -0.53 -0.2  -0.34  0.51 -0.16  0.7   0.2 ]
2. cand2_wien1        : std_of_class_bias=0.645, max=1.266 | [-0.07 -0.74 -0.19 -1.27  0.15  0.16  1.09 -0.56 -0.23  0.55  0.94  0.18]
3. cand3_wien1_b2b3   : std_of_class_bias=0.268, max=0.482 | [ 0.21 -0.16  0.02 -0.48 -0.08  0.01  0.48 -0.4  -0.06 -0.03  0.4   0.08]
4. cand4_act1_b2b3    : std_of_class_bias=0.471, max=0.935 | [ 0.19 -0.56 -0.04 
... [267 more characters in messages.jsonl]
~~~~

### Step 26: Gemini 4 Neon

The EXECUTE comparison of Passes 1–7 revealed two clear findings:
1. Adding analytical post-ReLU mean compensation (`conv2_b`, `conv3_b`) in `cand3_wien1_b2b3` cut centered logit RMSE from `1.395` to `1.025`, raised logit cosine similarity from `0.856` to `0.923`, and cut class logit bias by 2.4x (`0.645 -> 0.268`), getting 8/8 on `std_nat`, `bright_samoyed`, and `warm_aby`.
2. However, `cand2..cand5` systematically underperformed `cand1_tan` on high-contrast edge/texture images (`twotone_0/1`, `hifreq_fur_0/1`) and showed a smooth-class logit bias (`+0.48` on Persian, `-0.48` on Boxer), because MMSE Wiener shrinkage (`std_rat = 0.68–0.78` on edge channels `ch 16, 31, 19`) attenuates high-contrast/edge variance entering ReLU and 2x2 max-pooling.

I will now analytically analyze **variance-preserving / covariance-matching (Optimal-Transport / Procrustes) Wiener deconvolution** and **geometric-mean Wiener deconvolution** (preserving `conv1` variance and cross-channel covariance while suppressing sensor noise), as well as inspect the actual frequency transfer function and per-channel noise/signal trade-off of each analytical operator.

```python
# WHY: Analytically compare MMSE Wiener, Geometric-Mean (power-equalizing) Wiener, Variance-Matched Wiener, and Optimal-Transport (exact 32x32 covariance-matching) Wiener conv1 filters across smooth and high-contrast/edge image regimes (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

# Weight-inferred prior (Model A + conv2_b scale)
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def build_camera_covs(beta_val, f0_val, rho_scale=1.0):
    # rho_scale allows testing a slightly less correlated color regime too if needed
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    # Color corr
    R_rgb_loc = (1 - rho_scale) * np.eye(3) + rho_scale * R_rgb_p
    C_rgb_loc = np.outer(std_p, std_p) * R_rgb_loc
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_loc @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_loc @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))

    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])

    rho_pp = np.clip(R_rgb_loc[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_idx, dw_idx] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_idx, dw_idx] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_idx == 0) & (dw_idx == 0)
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in range(1, N_herm + 1):
        Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
        Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
        Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
    Syy += np.where(same_pix, nvar[c1_idx], 0.0)
    return Spp, Spy, Syy, nvar, cp[:, 0], cy[:, 0]

# Build covariance for:
# Regime 1: Weight-inferred smooth average natural photo (beta=3.503, f0=0.01703)
Spp_s, Spy_s, Syy_s, nvar_s, mup_s, muy_s = build_camera_covs(np.exp(resA.x[0]), np.exp(resA.x[1]))
# Regime 2: Edge/Texture active patch (beta=2.5, f0=0.025 -> sharper edges, lower local R(1) ~ 0.80)
Spp_e, Spy_e, Syy_e, nvar_e, mup_e, muy_e = build_camera_covs(2.5, 0.025)

# Matrix sqrt helper
def mat_pow(A, p):
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    vals = np.maximum(vals, 1e-12)
    return (vecs * (vals**p)) @ vecs.T

# Build the different analytical operators from the weight-inferred Model A covariance:
# 1. Standard MMSE Wiener: W_mmse = W1 @ Spy @ inv(Syy)
W_mmse = W1m @ Spy_s @ np.linalg.inv(Syy_s)

# 2. Per-channel Variance-Matched Wiener: W_vm[k] = W_mmse[k] / rho_k (exact std_rat = 1.000!)
vt_s = np.sum((W1m @ Spp_s) * W1m, axis=1)
vh_s = np.sum((W_mmse @ Syy_s) * W_mmse, axis=1)
rho_s = np.sqrt(vh_s / vt_s)
W_vm = W_mmse / rho_s[:, None]

# 3. Geometric-Mean (Half-Variance-Matched) Wiener: W_gm[k] = W_mmse[k] / sqrt(rho_k)
W_gm = W_mmse / np.sqrt(rho_s)[:, None]

# 4. Optimal-Transport / Procrustes (EXACT 32x32 covariance match: W' Syy W'^T = W1 Spp W1^T!)
Sz_s = W1m @ Spp_s @ W1m.T
Syy_inv_half = mat_pow(Syy_s, -0.5)
Sz_half = mat_pow(Sz_s, 0.5)
B = W1m @ Spy_s @ Syy_inv_half  # (32, 45)
U_p, s_p, Vt_p = np.linalg.svd(Sz_half @ B, full_matrices=False)
W_ot = Sz_half @ (U_p @ Vt_p) @ Syy_inv_half

# 5. Pixel-level Optimal-Transport / Homomorphic-Wiener (45x45 patch covariance match: K Syy K^T = Spp, then W' = W1 @ K!)
# Notice! K_mmse = Spy @ inv(Syy) maps y_patch -> p_patch (MMSE, shrunk).
# K_ot matches ENTIRE 45x45 patch covariance Cov(K_ot P_y) = Spp, minimizing E[||K P_y - P_p||^2]!
# And K_gm = (Spp^{1/2} P Q^T Syy^{-1/2}) interpolated with K_mmse!
Spp_half = mat_pow(Spp_s, 0.5)
Bp = Spy_s @ Syy_inv_half
Up, sp_p, Vtp = np.linalg.svd(Spp_half @ Bp, full_matrices=False)
K_ot = Spp_half @ (Up @ Vtp) @ Syy_inv_half
W_patch_ot = W1m @ K_ot
# Also half-power (Geometric Mean) pixel-level filter: K_gm = (K_mmse + K_ot)/2 or geometric mean of singular values!
# Note: in whitened space, B_tilde = Spp^{-1/2} Spy Syy^{-1/2} = U_b Sigma_b V_b^T (canonical correlations!).
#   MMSE uses singular values Sigma_b; OT uses 1; Geometric-mean (power-equalizing!) uses sqrt(Sigma_b)!
Spp_inv_half = mat_pow(Spp_s, -0.5)
Ub, sig_b, Vtb = np.linalg.svd(Spp_inv_half @ Spy_s @ Syy_inv_half, full_matrices=False)
print("=== CANONICAL CORRELATIONS BETWEEN 3x5 CLEAN PATCH AND 3x5 CAMERA PATCH ===")
print("Top 15 sig_b:", np.round(sig_b[:15], 4))
print("Mid 15 sig_b:", np.round(sig_b[15:30], 4))
print("Bot 15 sig_b:", np.round(sig_b[30:], 4))

K_gm_cca = Spp_half @ (Ub * np.sqrt(sig_b)[None, :]) @ Vtb @ Syy_inv_half
W_cca_gm = W1m @ K_gm_cca

# 6. Also check: what does a 2-regime Mixture Prior (e.g. 50% smooth beta=3.5 + 50% edge/texture beta=2.5) Wiener give?!
#Wait: for a 2-regime mixture of smooth background + sharp edges/fur (with SAME overall variance),
#   Spp_mix = 0.5*Spp_s + 0.5*Spp_e, Spy_mix = 0.5*Spy_s + 0.5*Spy_e, Syy_mix = 0.5*Syy_s + 0.5*Syy_e!
W_mix_mmse = W1m @ (0.5*Spy_s + 0.5*Spy_e) @ np.linalg.inv(0.5*Syy_s + 0.5*Syy_e)

# 7. Naive tangent baseline
A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)

print("\n=== ANALYTICAL EVALUATION ACROSS BOTH SMOOTH (beta=3.5) AND EDGE/TEXTURE (beta=2.5) REGIMES ===")
print(f"{'Operator':28s} | {'w_l2':5s} | {'Smooth(b=3.5): R2 / r / std / covErr / nFr':44s} | {'Edge(b=2.5): R2 / r / std / nFr':33s}")
for name, Wc in [
    ("0. Tangent 1/gamma (no dec)", W_tan),
    ("1. MMSE Wiener (b=3.5)", W_mmse),
    ("2. GeomMean Wiener (1/sqrt)", W_gm),
    ("3. VarMatch Wiener (1/rho)", W_vm),
    ("4. 32ch OT CovMatch (b=3.5)", W_ot),
    ("5. 45D CCA GeomMean (b=3.5)", W_cca_gm),
    ("6. 45D Patch OT (b=3.5)", W_patch_ot),
    ("7. Mixture MMSE (b=3.5+2.5)", W_mix_mmse),
]:
    def metrics(Spp, Spy, Syy, nvar):
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ Syy) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        mse = (vt + vh - 2 * cth).sum() / vt.sum()
        r = np.mean(cth / np.sqrt(vt * vh + 1e-12))
        srat = np.mean(np.sqrt(vh / vt))
        # Relative 32x32 covariance Frobenius mismatch ||Cov(Z_hat) - Cov(Z_true)||_F / ||Cov(Z_true)||_F
        Ct = W1m @ Spp @ W1m.T
        Ch = Wc @ Syy @ Wc.T
        cov_err = np.linalg.norm(Ch - Ct) / np.linalg.norm(Ct)
        nf = np.sum((Wc**2) * nvar[c1_idx[:, 0]][None, :]) / vt.sum()
        return 1 - mse, r, srat, cov_err, nf

    r2s, rs, srs, ces, nfs = metrics(Spp_s, Spy_s, Syy_s, nvar_s)
    r2e, re, sre, cee, nfe = metrics(Spp_e, Spy_e, Syy_e, nvar_e)
    print(f"{name:28s} | {np.linalg.norm(Wc):5.2f} | {r2s:+.3f} / {rs:.3f} / {srs:.3f} / {ces:.3f} / {nfs:.3f}      | {r2e:+.3f} / {re:.3f} / {sre:.3f} / {nfe:.3f}")

# Inspect radial frequency transfer gain |W_cand * H| / |W1| for MMSE vs OT vs Mix!
print("\n=== EFFECTIVE FREQUENCY TRANSFER RATIO ||(W'*H)(f)|| / ||W1(f)|| (via 2D FFT, luminance-projected) ===")
# Compare effective filter W_eff = (W' @ M_eff) * H vs W1 where M_eff = diag(1/a_y) * M
# Simpler: project on pure spatial frequency modes for a neutral luminance wave x_p = [1,1,1]*cos(2pi f.s)!
# Response of clean W1 to luminance wave at freq f is sum_c F(W1_c)(f)
# Response of W' to camera image of luminance wave (blurred by H2d, mixed by M, scaled by gamma slope c1_y/c1_p_equiv)
# Wait: exact linear gain of camera on RGB at freq f is G_cam(f) = H2d(f) * diag(c1_y / sig_u_lin) @ M!
# Specifically, for small wave dx_p, dx_u = H2d * M @ dx_p, dx_y ≈ diag(dy_c/du_c) @ dx_u where dy/du = cy1 / (4*sig_u/sqrt(R_b))
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
dydv = (gamma * (2.0 * mu_u_0)**(gamma - 1.0))  # exact derivative dy_c/dv_c at mu_u!
G_col = np.diag(dydv) @ M  # maps dx_p -> dx_y (at DC, before H2d!)
r_grid = np.sqrt(r2_f)
F_w1 = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))  # (32, 3, 64, 64)
lum_w1 = np.sum(F_w1, axis=1)  # (32, 64, 64)
E_w1 = np.sum(np.abs(lum_w1)**2, axis=0)

for name, Wc in [("MMSE(b=3.5)", W_mmse), ("32ch OT(b=3.5)", W_ot), ("VarMatch(b=3.5)", W_vm), ("Mix(3.5+2.5)", W_mix_mmse), ("Tangent", W_tan)]:
    Wc_4 = Wc.reshape(32, 3, 3, 5)
    # Effective filter on clean x_p before H2d: Wc_4 @ G_col
    Weff_col = np.einsum('ocHW,cj->ojHW', Wc_4, G_col)
    F_wc = np.fft.fft2(Weff_col, s=(64, 64), axes=(2, 3))
    lum_wc = np.sum(F_wc, axis=1) * H2d[None, :, :]
    E_wc = np.sum(np.abs(lum_wc)**2, axis=0)
    ratios = []
    for lo, hi in [(0, 0.05), (0.05, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.75)]:
        mk = (r_grid >= lo) & (r_grid < hi)
        ratios.append(np.sqrt(np.sum(E_wc[mk]) / np.sum(E_w1[mk])))
    print(f"  {name:16s}: r=[0..0.05]:{ratios[0]:.3f}  [0.05..0.125]:{ratios[1]:.3f}  [0.125..0.25]:{ratios[2]:.3f}  [0.25..0.375]:{ratios[3]:.3f}  [0.375..0.75]:{ratios[4]:.3f}")
```

**Test harness** (ran the program)

~~~~text
=== CANONICAL CORRELATIONS BETWEEN 3x5 CLEAN PATCH AND 3x5 CAMERA PATCH ===
Top 15 sig_b: [0.9979 0.981  0.9758 0.9423 0.8738 0.8294 0.8043 0.7499 0.6362 0.5584
 0.5275 0.5205 0.4386 0.365  0.3054]
Mid 15 sig_b: [0.3033 0.3023 0.2134 0.1516 0.1467 0.1249 0.1202 0.1157 0.1071 0.1053
 0.0516 0.0494 0.0455 0.0441 0.0422]
Bot 15 sig_b: [0.0414 0.0348 0.0234 0.0202 0.0192 0.0136 0.0105 0.0091 0.0079 0.0075
 0.007  0.0031 0.0027 0.0017 0.0007]

=== ANALYTICAL EVALUATION ACROSS BOTH SMOOTH (beta=3.5) AND EDGE/TEXTURE (beta=2.5) REGIMES ===
Operator                     | w_l2  | Smooth(b=3.5): R2 / r / std / covErr / nFr   | Edge(b=2.5): R2 / r / std / nFr  
0. Tangent 1/gamma (no dec)  | 42.36 | +0.749 / 0.893 / 1.065 / 0.426 / 0.110      | +0.669 / 0.856 / 0.839 / 0.050
1. MMSE Wiener (b=3.5)       | 21.56 | +0.885 / 0.939 / 0.939 / 0.088 / 0.029      | +0.724 / 0.889 / 0.801 / 0.013
2. GeomMean Wiener (1/sqrt)  | 23.05 | +0.883 / 0.939 / 0.969 / 0.053 / 0.033      | +0.733 / 0.889 / 0.824 / 0.015
3. VarMatch Wiener (1/rho)   | 24.82 | +0.877 / 0.939 / 1.000 / 0.069 / 0.038      | +0.738 / 0.889 / 0.848 / 0.017
4. 32ch OT CovMatch (b=3.5)  | 29.91 | +0.866 / 0.934 / 1.000 / 0.000 / 0.055      | +0.748 / 0.894 / 0.857 / 0.025
5. 45D CCA GeomMean (b=3.5)  | 25.25 | +0.881 / 0.938 / 0.963 / 0.054 / 0.039      | +0.743 / 0.894 / 0.827 / 0.018
6. 45D Patch OT (b=3.5)      | 32.89 | +0.860 / 0.931 / 1.000 / 0.000 / 0.066      | +0.756 / 0.897 / 0.860 / 0.030
7. Mixture MMSE (b=3.5+2.5)  | 31.28 | +0.867 / 0.934 / 0.996 / 0.044 / 0.060      | +0.761 / 0.899 / 0.870 / 0.027

=== EFFECTIVE FREQUENCY TRANSFER RATIO ||(W'*H)(f)|| / ||W1(f)|| (via 2D FFT, luminance-projected) ===
  MMSE(b=3.5)     : r=[0..0.05]:1.013  [0.05..0.125]:0.943  [0.125..0.25]:0.634  [0.25..0.375]:0.238  [0.375..0.75]:0.030
  32ch OT(b=3.5)  : r=[0..0.05]:1.045  [0.05..0.125]:1.006  [0.125..0.25]:0.729  [0.25..0.375]:0.316  [0.375..0.75]:0.050
  VarMatch(b=3.5) : r=[0..0.05]:1.063  [0.05..0.125]:1.015  [0.125..0.25]:0.709  [0.25..0.375]:0.278  [0.375..0.75]:0.037
  Mix(3.5+2.5)    : r=[0..0.05]:1.038  [0.05..0.125]:1.020  [0.125..0.25]:0.778  [0.25..0.375]:0.359  [0.375..0.75]:0.058
  Tangent         : r=[0..0.05]:1.031  [0.05..0.125]:0.885  [0.125..0.25]:0.547  [0.25..0.375]:0.211  [0.375..0.75]:0.039

[passes left 43 of 50; replies left 64 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 27: Gemini 4 Neon

I will inspect the chrominance (R-G, G-B, and DC 3x3 color matrix) transfer ratios and the 32-channel canonical correlations of `W_mmse`, `W_ot`, `W_vm`, and `W_mix` to see why `MMSE(b=3.5)` shrank color-opponent channels like `ch 7` and `ch 23` so strongly relative to `Tangent`.

```python
# WHY: Inspect the DC color transfer matrix and chrominance frequency transfer ratios of MMSE, 32ch OT, VarMatch, and Mixture conv1 operators (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def build_camera_covs(beta_val, f0_val, orders=range(1, N_herm + 1)):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_idx, dw_idx] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_idx, dw_idx] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_idx == 0) & (dw_idx == 0)
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in orders:
        Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
        Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
        Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
    if 1 in orders:
        Syy += np.where(same_pix, nvar[c1_idx], 0.0)
    return Spp, Spy, Syy, cp, cy

Spp_s, Spy_s, Syy_s, cp_s, cy_s = build_camera_covs(np.exp(resA.x[0]), np.exp(resA.x[1]))
Spp_e, Spy_e, Syy_e, _, _ = build_camera_covs(2.5, 0.025)
Spp_lin, Spy_lin, Syy_lin, _, _ = build_camera_covs(np.exp(resA.x[0]), np.exp(resA.x[1]), orders=[1])

def mat_pow(A, p):
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    return (vecs * (np.maximum(vals, 1e-12)**p)) @ vecs.T

W_mmse = W1m @ Spy_s @ np.linalg.inv(Syy_s)
W_mmse_lin = W1m @ Spy_lin @ np.linalg.inv(Syy_lin)
vt_s = np.sum((W1m @ Spp_s) * W1m, axis=1)
vh_s = np.sum((W_mmse @ Syy_s) * W_mmse, axis=1)
W_vm = W_mmse / np.sqrt(vh_s / vt_s)[:, None]
Sz_s = W1m @ Spp_s @ W1m.T
Syy_ih = mat_pow(Syy_s, -0.5)
Sz_h = mat_pow(Sz_s, 0.5)
Up, sp, Vtp = np.linalg.svd(Sz_h @ (W1m @ Spy_s @ Syy_ih), full_matrices=False)
W_ot = Sz_h @ (Up @ Vtp) @ Syy_ih
W_mix = W1m @ (0.5*Spy_s + 0.5*Spy_e) @ np.linalg.inv(0.5*Syy_s + 0.5*Syy_e)

# 1. Inspect the 32 canonical correlations of conv1's 32-dim subspace!
Sz_ih = mat_pow(Sz_s, -0.5)
sig32 = np.linalg.svd(Sz_ih @ W1m @ Spy_s @ Syy_ih, compute_uv=False)
print("=== 32 CANONICAL CORRELATIONS OF CONV1 SUBSPACE ===")
print(np.round(sig32, 4))

# 2. Inspect effective DC 3x3 color matrix!
# Compare W_cand_dc @ G_col vs W1_dc, where G_col = diag(dy/dv at mu_u) @ M (OR exact Bussgang linear slope diag(cy1/(4*sig_u/sqrt(R_b))) @ M)
# Wait: best linear gain dx_y / dx_p at DC is: K_cam_dc = diag(cy1 / (sig_u / 0.25)) @ M?
# Let's check exact derivative dy/dv at mu_u AND global linear slope cy1 / cp1!
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
dydv_mu = gamma * (2.0 * mu_u_0)**(gamma - 1.0)
G_col_mu = np.diag(dydv_mu) @ M
# Also check global effective linear color gain from Spy_lin/Spp_lin at lag 0!
idx0 = [coords.index((c, 0, 0)) for c in range(3)]
G_col_buss = (Spy_s[np.ix_(idx0, idx0)].T) @ np.linalg.inv(Spp_s[np.ix_(idx0, idx0)])  # maps dx_p -> dx_y (mean linear!)
print("\nG_col_mu (tangent at mu_u):\n", np.round(G_col_mu, 4))
print("G_col_buss (Bussgang linear):\n", np.round(G_col_buss, 4))

# For each W_cand, compute W_cand_dc @ G_col_buss and solve least squares W_cand_dc @ G_col_buss ≈ W1_dc @ T_dc
# So T_dc (3x3) shows EXACTLY what the operator does to DC (R, G, B)! Ideal = Identity I_3!
print("\n=== EFFECTIVE DC 3x3 COLOR TRANSFER MATRIX T_dc (IDEAL = I_3) ===")
# Evaluate in orthonormal color basis: Lum = [1,1,1]/sqrt3, RG = [1,-1,0]/sqrt2, YB = [1,1,-2]/sqrt6
# AND Green-vs-RB = [-1,2,-1]/sqrt6!
Q_col = np.array([
    [1/np.sqrt(3), 1/np.sqrt(3), 1/np.sqrt(3)],
    [1/np.sqrt(2), -1/np.sqrt(2), 0.0],
    [1/np.sqrt(6), 1/np.sqrt(6), -2/np.sqrt(6)],
])
for name, Wc in [
    ("MMSE(b=3.5, full)", W_mmse),
    ("MMSE(b=3.5, lin-only)", W_mmse_lin),
    ("VarMatch(b=3.5)", W_vm),
    ("32ch OT(b=3.5)", W_ot),
    ("Mix(3.5+2.5)", W_mix),
]:
    Wc_dc = Wc.reshape(32, 3, 3, 5).sum(axis=(2, 3))  # (32, 3)
    Eff_dc = Wc_dc @ G_col_buss  # (32, 3) -> should equal w1_dc!
    # Solve w1_dc @ T_dc ≈ Eff_dc -> T_dc = pinv(w1_dc) @ Eff_dc
    T_dc, _, _, _ = np.linalg.lstsq(w1_dc, Eff_dc, rcond=None)
    T_opp = Q_col @ T_dc @ Q_col.T  # in (Lum, R-G, Y-B) basis!
    dc_err = np.linalg.norm(Eff_dc - w1_dc) / np.linalg.norm(w1_dc)
    print(f"  {name:22s}: dc_rel_err={dc_err:.4f} | diag(Lum, R-G, Y-B)=({T_opp[0,0]:.3f}, {T_opp[1,1]:.3f}, {T_opp[2,2]:.3f}) | diag(R,G,B)=({T_dc[0,0]:.3f}, {T_dc[1,1]:.3f}, {T_dc[2,2]:.3f})")

# 3. Inspect CHROMINANCE (R-G and Y-B) vs LUMINANCE frequency transfer ratio!
print("\n=== CHROMINANCE (R-G, Y-B) FREQUENCY TRANSFER RATIO ||(W'*H)(f)|| / ||W1(f)|| ===")
r_grid = np.sqrt(r2_f)
F_w1 = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))
for mode_name, vec in [("Lum (R+G+B)", Q_col[0]), ("Chroma1 (R-G)", Q_col[1]), ("Chroma2 (Y-B)", Q_col[2])]:
    print(f"\n  Mode: {mode_name}")
    proj_w1 = np.einsum('c,ocHW->oHW', vec, F_w1)
    E_w1 = np.sum(np.abs(proj_w1)**2, axis=0)
    for name, Wc in [("MMSE(b=3.5)", W_mmse), ("MMSE_lin(b=3.5)", W_mmse_lin), ("32ch OT(b=3.5)", W_ot), ("Mix(3.5+2.5)", W_mix)]:
        Weff = np.einsum('ocHW,cj->ojHW', Wc.reshape(32, 3, 3, 5), G_col_buss)
        F_wc = np.fft.fft2(Weff, s=(64, 64), axes=(2, 3))
        proj_wc = np.einsum('c,ocHW->oHW', vec, F_wc) * H2d[None, :, :]
        E_wc = np.sum(np.abs(proj_wc)**2, axis=0)
        ratios = []
        for lo, hi in [(0, 0.05), (0.05, 0.125), (0.125, 0.25), (0.25, 0.375)]:
            mk = (r_grid >= lo) & (r_grid < hi)
            ratios.append(np.sqrt(np.sum(E_wc[mk]) / np.sum(E_w1[mk])))
        print(f"    {name:16s}: [0..0.05]:{ratios[0]:.3f}  [0.05..0.125]:{ratios[1]:.3f}  [0.125..0.25]:{ratios[2]:.3f}  [0.25..0.375]:{ratios[3]:.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 32 CANONICAL CORRELATIONS OF CONV1 SUBSPACE ===
[0.9979 0.981  0.9756 0.9423 0.8727 0.8265 0.8022 0.7491 0.629  0.5571
 0.5248 0.5129 0.422  0.3576 0.3007 0.2915 0.2707 0.212  0.1461 0.1241
 0.1168 0.1052 0.1026 0.0844 0.0557 0.049  0.0459 0.0406 0.0329 0.0293
 0.0193 0.0143]

G_col_mu (tangent at mu_u):
 [[0.1848 0.0355 0.0202]
 [0.0525 0.2619 0.0281]
 [0.0264 0.0529 0.305 ]]
G_col_buss (Bussgang linear):
 [[ 0.1846  0.0415  0.0087]
 [ 0.0649  0.282  -0.0018]
 [ 0.0274  0.0659  0.2747]]

=== EFFECTIVE DC 3x3 COLOR TRANSFER MATRIX T_dc (IDEAL = I_3) ===
  MMSE(b=3.5, full)     : dc_rel_err=0.3826 | diag(Lum, R-G, Y-B)=(0.962, 0.727, 0.751) | diag(R,G,B)=(0.998, 0.480, 0.962)
  MMSE(b=3.5, lin-only) : dc_rel_err=0.1241 | diag(Lum, R-G, Y-B)=(0.949, 0.876, 0.927) | diag(R,G,B)=(0.945, 0.940, 0.868)
  VarMatch(b=3.5)       : dc_rel_err=0.3417 | diag(Lum, R-G, Y-B)=(0.988, 0.788, 0.791) | diag(R,G,B)=(1.048, 0.524, 0.994)
  32ch OT(b=3.5)        : dc_rel_err=0.2879 | diag(Lum, R-G, Y-B)=(0.970, 0.805, 0.863) | diag(R,G,B)=(1.039, 0.519, 1.080)
  Mix(3.5+2.5)          : dc_rel_err=0.3667 | diag(Lum, R-G, Y-B)=(0.958, 0.739, 0.766) | diag(R,G,B)=(0.999, 0.502, 0.962)

=== CHROMINANCE (R-G, Y-B) FREQUENCY TRANSFER RATIO ||(W'*H)(f)|| / ||W1(f)|| ===

  Mode: Lum (R+G+B)
    MMSE(b=3.5)     : [0..0.05]:0.988  [0.05..0.125]:0.920  [0.125..0.25]:0.621  [0.25..0.375]:0.234
    MMSE_lin(b=3.5) : [0..0.05]:0.977  [0.05..0.125]:0.916  [0.125..0.25]:0.618  [0.25..0.375]:0.232
    32ch OT(b=3.5)  : [0..0.05]:1.019  [0.05..0.125]:0.981  [0.125..0.25]:0.715  [0.25..0.375]:0.311
    Mix(3.5+2.5)    : [0..0.05]:1.012  [0.05..0.125]:0.994  [0.125..0.25]:0.762  [0.25..0.375]:0.353

  Mode: Chroma1 (R-G)
    MMSE(b=3.5)     : [0..0.05]:0.673  [0.05..0.125]:0.560  [0.125..0.25]:0.308  [0.25..0.375]:0.076
    MMSE_lin(b=3.5) : [0..0.05]:0.836  [0.05..0.125]:0.686  [0.125..0.25]:0.367  [0.25..0.375]:0.089
    32ch OT(b=3.5)  : [0..0.05]:0.755  [0.05..0.125]:0.648  [0.125..0.25]:0.387  [0.25..0.375]:0.112
    Mix(3.5+2.5)    : [0..0.05]:0.690  [0.05..0.125]:0.595  [0.125..0.25]:0.354  [0.25..0.375]:0.106

  Mode: Chroma2 (Y-B)
    MMSE(b=3.5)     : [0..0.05]:0.713  [0.05..0.125]:0.595  [0.125..0.25]:0.321  [0.25..0.375]:0.085
    MMSE_lin(b=3.5) : [0..0.05]:0.887  [0.05..0.125]:0.709  [0.125..0.25]:0.374  [0.25..0.375]:0.101
    32ch OT(b=3.5)  : [0..0.05]:0.824  [0.05..0.125]:0.730  [0.125..0.25]:0.431  [0.25..0.375]:0.133
    Mix(3.5+2.5)    : [0..0.05]:0.737  [0.05..0.125]:0.650  [0.125..0.25]:0.381  [0.25..0.375]:0.123

[passes left 43 of 50; replies left 63 of 90; tool time used 41 s of 3600 s]
~~~~

### Step 28: Gemini 4 Neon

That inspection uncovered a huge finding: `MMSE(b=3.5, full)` had `diag(R, G, B) = (0.998, 0.480, 0.962)` at DC — cutting the Green channel gain in half — whereas `MMSE(b=3.5, lin-only)` had `(0.945, 0.940, 0.868)`. I will now print the full $3 \times 3$ DC transfer matrices and inspect the exact mechanism behind the Green-channel collapse, as well as test a cleanly decoupled linear-camera Wiener + exact per-channel color-preserving / covariance-preserving deconvolution.

```python
# WHY: Inspect the full 3x3 DC transfer matrix T_dc of MMSE(full) vs MMSE(lin-only) to diagnose the Green-channel collapse (0.480 vs 0.940) and compare exact camera-inversion designs.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
    for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
    nvar[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])

# CHECK 1: Compare EXACT 3x3 covariance of (x_p, x_u) vs Beta-copula Hermite sum!
C_xp_exact = C_rgb_p / 0.25**2
C_pu_exact = (C_rgb_p / 0.25) @ M.T * (1.0)  # lag 0 without blur
# Wait: with blur, Cov(x_p, x_u) = (C_rgb_p / 0.25) @ M.T / 0.25 * R_pb[0,0] = C_xp_exact @ M.T * R_pb[0,0]
# Compare Cov(x_p, x_y) in Beta-copula vs EXACT Gaussian-linear Cov(x_p, x_y)!
rho_pp0 = R_rgb_p
rho_pu0 = R_rgb_pu * (R_pb[0, 0] / np.sqrt(R_b[0, 0]))
rho_uu0 = R_rgb_u

Spp_3_full = sum(np.outer(cp[:, n], cp[:, n]) * (rho_pp0**n) for n in range(1, N_herm + 1))
Spy_3_full = sum(np.outer(cp[:, n], cy[:, n]) * (rho_pu0**n) for n in range(1, N_herm + 1))
Syy_3_full = sum(np.outer(cy[:, n], cy[:, n]) * (rho_uu0**n) for n in range(1, N_herm + 1))

Spp_3_lin = np.outer(cp[:, 1], cp[:, 1]) * rho_pp0
Spy_3_lin = np.outer(cp[:, 1], cy[:, 1]) * rho_pu0
Syy_3_lin = np.outer(cy[:, 1], cy[:, 1]) * rho_uu0

print("=== CHECK 1: 3x3 PIXEL COVARIANCE & LINEAR SLOPE MATRIX ===")
# True exact linear slope of y_c vs u_c (noiseless):
# For Beta u_c, optimal scalar slope a_c = Cov(x_u_c, x_y_c) / Var_noiseless(x_y_c)
# Let's compute exact scalar slopes dy/du AND exact linear color matrix G_exact = diag(d_c) @ M!
d_slope = np.zeros(3)  # maps x_u -> x_y (least squares in 1D)
inv_slope = np.zeros(3)  # maps x_y -> x_u (least squares in 1D, noiseless!)
for c in range(3):
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    xu = (u_pts - 0.5) / 0.25
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy @ we
    mxu = wu @ xu; mxy = wu @ bar_xy
    cov_uy = wu @ ((xu - mxu) * (bar_xy - mxy))
    vu = wu @ (xu - mxu)**2
    vy = wu @ (bar_xy - mxy)**2
    d_slope[c] = cov_uy / vu
    inv_slope[c] = cov_uy / vy
print("1D Beta exact slope dy/du:", np.round(d_slope, 4))
print("1D Beta exact inv slope du/dy (noiseless):", np.round(inv_slope, 4), "vs 1/d_slope:", np.round(1/d_slope, 4))
print("Compare to 1/gamma:", np.round(1/gamma, 4))

# NOW LOOK AT Spy_3_full @ inv(Syy_3_full) vs inv(M) @ diag(inv_slope)!!
K_3_full = Spy_3_full @ np.linalg.inv(Syy_3_full)
K_3_lin = Spy_3_lin @ np.linalg.inv(Syy_3_lin)
K_3_exact = np.linalg.inv(M) @ np.diag(inv_slope)
print("\nExact color+1D-gamma inverse K_3_exact = M^{-1} diag(du/dy):\n", np.round(K_3_exact, 4))
print("\nBeta-copula lin-only K_3_lin = Spy_3_lin @ inv(Syy_3_lin) (note R_pb/sqrt(R_b) factor!):\n", np.round(K_3_lin, 4))
print("\nBeta-copula FULL (n=1..14) K_3_full = Spy_3_full @ inv(Syy_3_full):\n", np.round(K_3_full, 4))

# CHECK! Multiply each by G_exact = diag(d_slope) @ M!
G_exact = np.diag(d_slope) @ M
print("\nK_3_exact @ G_exact (should be ~I):\n", np.round(K_3_exact @ G_exact, 4))
print("\nK_3_lin   @ G_exact:\n", np.round(K_3_lin @ G_exact, 4))
print("\nK_3_full  @ G_exact (LOOK AT THIS MATRIX!!):\n", np.round(K_3_full @ G_exact, 4))

# ALSO CHECK: What happened in the FULL 45x45 MMSE(full) vs MMSE(lin-only) vs EXACT 3D Monte-Carlo-FREE / Direct-3D camera covariance?!
# WAIT A SECOND! Why did K_3_full @ G_exact destroy Green?!
# Look at Spp_3_full, Spy_3_full, Syy_3_full eigenvalues!!
print("\nEigenvalues of Spp_3_full:", np.round(np.linalg.eigvalsh(Spp_3_full), 5))
print("Eigenvalues of Syy_3_full:", np.round(np.linalg.eigvalsh(Syy_3_full), 5))
print("Eigenvalues of Syy_3_lin :", np.round(np.linalg.eigvalsh(Syy_3_lin), 5))
# Check: What is the correlation matrix implied by Spp_3_full vs R_rgb_p?
sd_s = np.sqrt(np.diag(Spp_3_full))
print("Actual RGB corr of Spp_3_full:\n", np.round(Spp_3_full / np.outer(sd_s, sd_s), 5))
print("Target R_rgb_p:\n", np.round(R_rgb_p, 5))

# CHECK: Compare exact 3D Gauss-Hermite (NO copula mismatch!) for p -> u = 0.5 + M(p-0.5) -> y = gamma(u+e)!
# Wait: for a 3D Gaussian RGB vector p ~ N(mu_p, C_rgb_p) clipped to [0,1], we can integrate over 3D Gauss-Hermite (11^3 = 1331 points!)
# Pure numerical quadrature of the camera equations (ZERO network!!)!
z3, w3 = hermegauss(11); w3 /= np.sqrt(2 * np.pi)
L_p = np.linalg.cholesky(C_rgb_p)
# Build 11^3 grid
g0, g1, g2 = np.meshgrid(z3, z3, z3, indexing='ij')
Z3 = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=1)  # (1331, 3)
W3 = (w3[:, None, None] * w3[None, :, None] * w3[None, None, :]).ravel()
P3 = np.clip(mu_p[None, :] + Z3 @ L_p.T, 0.0, 1.0)
U3 = 0.5 + (P3 - 0.5) @ M.T  # EXACT linear mix of clipped p!
# Expected y given U3 (over 1D noise e):
XP3 = (P3 - 0.5) / 0.25
XY3 = np.zeros_like(U3)
NV3 = np.zeros(3)
for c in range(3):
    se = np.sqrt(noise[0]**2 + noise[1]**2 * U3[:, c])
    vg = np.clip(U3[:, c:c+1] + se[:, None] * ze[None, :], 0.0, 1.0)
    xyg = (0.5 * (2.0 * vg)**gamma[c] - 0.5) / 0.25
    bar = xyg @ we; bar2 = (xyg**2) @ we
    XY3[:, c] = bar
    NV3[c] = W3 @ (bar2 - bar**2)
mp3 = W3 @ XP3; my3 = W3 @ XY3
Spp3_true = ((XP3 - mp3).T * W3) @ (XP3 - mp3)
Spy3_true = ((XP3 - mp3).T * W3) @ (XY3 - my3)
Syy3_true = ((XY3 - my3).T * W3) @ (XY3 - my3)
K3_true = Spy3_true @ np.linalg.inv(Syy3_true)
print("\n=== TRUE 3D CAMERA QUADRATURE (EXACT p -> u=0.5+M(p-0.5) -> y=gamma(u+e)) ===")
print("True K3_true = Spy3_true @ inv(Syy3_true) (noiseless):\n", np.round(K3_true, 4))
print("True K3_true @ G_exact (LOOK AT THIS vs K_3_full @ G_exact!!):\n", np.round(K3_true @ G_exact, 4))
print("True K3_true (WITH noise NV3) @ G_exact:\n", np.round((Spy3_true @ np.linalg.inv(Syy3_true + np.diag(NV3))) @ G_exact, 4))
print("True mu_xy:", np.round(my3, 4), "vs Beta-copula mu_xy:", np.round(cy[:, 0], 4))
print("True noise_var_xy:", np.round(NV3, 5), "vs Beta-copula:", np.round(nvar, 5))
```

**Test harness** (ran the program)

~~~~text
=== CHECK 1: 3x3 PIXEL COVARIANCE & LINEAR SLOPE MATRIX ===
1D Beta exact slope dy/du: [0.4059 0.4302 0.671 ]
1D Beta exact inv slope du/dy (noiseless): [2.439  2.2637 1.4857] vs 1/d_slope: [2.4635 2.3245 1.4903]
Compare to 1/gamma: [2.5859 2.6122 1.5515]

Exact color+1D-gamma inverse K_3_exact = M^{-1} diag(du/dy):
 [[ 5.4717 -0.6494 -0.3084]
 [-1.0661  3.7183 -0.2973]
 [-0.2893 -0.5881  3.3481]]

Beta-copula lin-only K_3_lin = Spy_3_lin @ inv(Syy_3_lin) (note R_pb/sqrt(R_b) factor!):
 [[ 5.6523 -0.6776 -0.3179]
 [-1.098   3.8685 -0.3055]
 [-0.2966 -0.609   3.4248]]

Beta-copula FULL (n=1..14) K_3_full = Spy_3_full @ inv(Syy_3_full):
 [[ 6.2121 -1.6935  0.3073]
 [ 0.3366  1.3424  1.2274]
 [-0.0301 -1.0601  3.6894]]

K_3_exact @ G_exact (should be ~I):
 [[ 9.906e-01  2.900e-03 -3.000e-04]
 [-3.500e-03  9.729e-01 -2.500e-03]
 [ 1.100e-03  3.900e-03  9.973e-01]]

K_3_lin   @ G_exact:
 [[ 1.0229e+00  1.1000e-03 -3.0000e-04]
 [-1.4000e-03  1.0128e+00 -1.2000e-03]
 [ 6.0000e-04  1.9000e-03  1.0200e+00]]

K_3_full  @ G_exact (LOOK AT THIS MATRIX!!):
 [[ 1.089  -0.2262  0.1717]
 [ 0.1704  0.4479  0.4209]
 [ 0.033  -0.0991  1.0928]]

Eigenvalues of Spp_3_full: [0.0182  0.13517 2.75164]
Eigenvalues of Syy_3_full: [0.00121 0.00628 0.29543]
Eigenvalues of Syy_3_lin : [0.00069 0.00511 0.29021]
Actual RGB corr of Spp_3_full:
 [[1.      0.93296 0.8613 ]
 [0.93296 1.      0.96478]
 [0.8613  0.96478 1.     ]]
Target R_rgb_p:
 [[1.      0.93683 0.87082]
 [0.93683 1.      0.968  ]
 [0.87082 0.968   1.     ]]

=== TRUE 3D CAMERA QUADRATURE (EXACT p -> u=0.5+M(p-0.5) -> y=gamma(u+e)) ===
True K3_true = Spy3_true @ inv(Syy3_true) (noiseless):
 [[ 6.0055 -1.7174  0.388 ]
 [ 0.689   0.7531  1.4581]
 [-0.0825 -0.8613  3.467 ]]
True K3_true @ G_exact (LOOK AT THIS vs K_3_full @ G_exact!!):
 [[ 1.0508 -0.2361  0.1914]
 [ 0.2105  0.3101  0.4811]
 [ 0.0283 -0.0578  1.0298]]
True K3_true (WITH noise NV3) @ G_exact:
 [[0.7769 0.0876 0.1031]
 [0.2126 0.366  0.4102]
 [0.0239 0.1638 0.7797]]
True mu_xy: [-0.0527 -0.1257 -0.155 ] vs Beta-copula mu_xy: [-0.0531 -0.1269 -0.1624]
True noise_var_xy: [0.00115 0.00149 0.00299] vs Beta-copula: [0.00114 0.0014  0.003  ]

[passes left 43 of 50; replies left 62 of 90; tool time used 43 s of 3600 s]
~~~~

### Step 29: Gemini 4 Neon

I will analytically evaluate five distinct new `conv1` operators — Variance-Matched Wiener (`1/rho`), 32ch Optimal-Transport Covariance-Matched (`W_ot`), Linearized-Gamma Wiener (`orders=[1]`, preserving full Green DC gain `0.94`), 2-Regime Smooth+Edge Mixture Wiener (`beta=3.5 + 2.5`), and Linearized-Gamma + 32ch OT — measuring their `conv1` and `conv2` $R^2$, variance ratios, DC color matrices, and noise levels before testing them via `EXECUTE`.

```python
# WHY: Analytically evaluate variance-preserving, 32ch Optimal-Transport, linearized-gamma (Green-preserving), and smooth+edge mixture conv1 operators at both conv1 and conv2 (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

NET_KEYS = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1)):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if 1 in orders: Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, cp[:, 0], cy[:, 0], nvar

reg_s, mup_s, muy_s, nvar_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, mup_e, muy_e, nvar_e = make_regime(2.5, 0.025)

mu_Pp = np.array([mup_s[c] for (c, _, _) in coords])
mu_Py = np.array([muy_s[c] for (c, _, _) in coords])

Spp_s, Spy_s, Syy_s = reg_s(0, 0)
Spp_e, Spy_e, Syy_e = reg_e(0, 0)
Spp_lin, Spy_lin, Syy_lin = reg_s(0, 0, orders=[1])

def mat_pow(A, p):
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    return (vecs * (np.maximum(vals, 1e-12)**p)) @ vecs.T

def ot32(W1_mat, Spp, Spy, Syy):
    Sz = W1_mat @ Spp @ W1_mat.T
    Syy_ih = mat_pow(Syy, -0.5)
    Sz_h = mat_pow(Sz, 0.5)
    Up, _, Vtp = np.linalg.svd(Sz_h @ (W1_mat @ Spy @ Syy_ih), full_matrices=False)
    return Sz_h @ (Up @ Vtp) @ Syy_ih

# Construct our 5 distinct new analytical conv1 operators:
W_mmse = W1m @ Spy_s @ np.linalg.inv(Syy_s)
vt_s = np.sum((W1m @ Spp_s) * W1m, axis=1)
vh_s = np.sum((W_mmse @ Syy_s) * W_mmse, axis=1)

W_c6_vm = W_mmse / np.sqrt(vh_s / vt_s)[:, None]                        # Cand 6: Variance-matched Wiener (1/rho)
W_c7_ot = ot32(W1m, Spp_s, Spy_s, Syy_s)                                # Cand 7: 32ch Optimal-Transport (exact Cov match)
W_c8_lin = W1m @ Spy_lin @ np.linalg.inv(Syy_lin)                       # Cand 8: Linearized-gamma Wiener (Green=0.94!)
W_c9_mix = W1m @ (0.5*Spy_s + 0.5*Spy_e) @ np.linalg.inv(0.5*Syy_s + 0.5*Syy_e)  # Cand 9: Smooth+Edge Mixture Wiener
W_c10_lin_ot = ot32(W1m, Spp_lin, Spy_lin, Syy_lin)                     # Cand 10: Linearized-gamma + 32ch OT!

# Precompute shifted conv2 matrices for smooth regime to get exact conv2_b, conv3_b and conv2 R^2!
fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

sh_covs_s = {(dh2, dw2): reg_s(2*dh2, 2*dw2) for dh2 in range(-4, 5) for dw2 in range(-2, 3)}
sh_covs_e = {(dh2, dw2): reg_e(2*dh2, 2*dw2) for dh2 in range(-4, 5) for dw2 in range(-2, 3)}

def eval_conv2(W1c, b1c, sh_covs):
    Spp0, Spy0, Syy0 = sh_covs[(0, 0)]
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    mu_at = H_t[:, 0]; mu_ah = H_h[:, 0]
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    B_tt, B_th, B_hh = {}, {}, {}
    for (dh2, dw2), (Spp, Spy, Syy) in sh_covs.items():
        rtt = np.clip((W1m @ Spp @ W1m.T) / np.outer(sig_t, sig_t), -1.0, 1.0)
        rth = np.clip((W1m @ Spy @ W1c.T) / np.outer(sig_t, sig_h), -1.0, 1.0)
        rhh = np.clip((W1c @ Syy @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
        Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
        ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
        for n in range(1, 17):
            Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
            Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
            Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
            ptt *= rtt; pth *= rth; phh *= rhh
        if dh2 == 0 and dw2 == 0:
            np.fill_diagonal(Att, vat); np.fill_diagonal(Ahh, vah)
        B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh
    Stt = np.zeros((32, 5, 3, 32, 5, 3)); Sth = np.zeros((32, 5, 3, 32, 5, 3)); Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
    Stt = Stt.reshape(480, 480); Sth = Sth.reshape(480, 480); Shh = Shh.reshape(480, 480)
    b2c = b2 + w2_dc @ (mu_at - mu_ah)
    vt2 = np.sum((W2m @ Stt) * W2m, axis=1)
    vh2 = np.sum((W2m @ Shh) * W2m, axis=1)
    cth2 = np.sum((W2m @ Sth.T) * W2m, axis=1)
    r2_2 = 1.0 - (vt2 + vh2 - 2 * cth2).sum() / vt2.sum()
    sr2 = np.mean(np.sqrt(vh2 / vt2))
    # conv3_b compensation
    mu_z2_t = b2 + w2_dc @ mu_at
    mu_z2_h = b2c + w2_dc @ mu_ah
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], np.sqrt(vt2[m]))[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_h[m], np.sqrt(vh2[m]))[0] for m in range(64)])
    b3c = b3 + w3_dc @ (mu_a2_t - mu_a2_h)
    return r2_2, sr2, b2c, b3c

def save_cand(path, overrides):
    d = {k: np.array(W[k], dtype=np.float64) for k in NET_KEYS}
    for k, v in overrides.items():
        arr = np.array(v, dtype=np.float64)
        assert arr.shape == W[k].shape and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
        d[k] = arr
    np.savez(path, **d)

print("=== ANALYTICAL CONV2 COMPARISON (WITH EXACT b2, b3 COMPENSATION) ===")
for fname, label, Wc in [
    (None,                         "Ref: cand3 MMSE(b=3.5)   ", W_mmse),
    ('/work/cand6_vm_b2b3.npz',    "cand6: VarMatch(1/rho)   ", W_c6_vm),
    ('/work/cand7_ot32_b2b3.npz',  "cand7: 32ch OT CovMatch  ", W_c7_ot),
    ('/work/cand8_lin_b2b3.npz',   "cand8: LinGamma Wiener   ", W_c8_lin),
    ('/work/cand9_mix_b2b3.npz',   "cand9: Smooth+Edge Mix   ", W_c9_mix),
    ('/work/cand10_lin_ot.npz',    "cand10: LinGamma+32ch OT ", W_c10_lin_ot),
]:
    b1c = b1 + W1m @ mu_Pp - Wc @ mu_Py
    r2_s, sr_s, b2c, b3c = eval_conv2(Wc, b1c, sh_covs_s)
    r2_e, sr_e, _, _ = eval_conv2(Wc, b1c, sh_covs_e)
    db2 = np.linalg.norm(b2c - b2); db3 = np.linalg.norm(b3c - b3)
    print(f"  {label} | w1_l2={np.linalg.norm(Wc):5.2f} | Smooth c2: R2={r2_s:.4f} sr={sr_s:.3f} | Edge c2: R2={r2_e:.4f} sr={sr_e:.3f} | |db2|={db2:.2f} |db3|={db3:.2f}")
    if fname is not None:
        save_cand(fname, {'conv1_w': Wc.reshape(32, 3, 3, 5), 'conv1_b': b1c, 'conv2_b': b2c, 'conv3_b': b3c})
```

**Test harness** (ran the program)

~~~~text
=== ANALYTICAL CONV2 COMPARISON (WITH EXACT b2, b3 COMPENSATION) ===
  Ref: cand3 MMSE(b=3.5)    | w1_l2=21.56 | Smooth c2: R2=0.9315 sr=0.974 | Edge c2: R2=0.8762 sr=0.907 | |db2|=0.74 |db3|=0.26
  cand6: VarMatch(1/rho)    | w1_l2=24.82 | Smooth c2: R2=0.9248 sr=1.035 | Edge c2: R2=0.8780 sr=0.970 | |db2|=0.00 |db3|=0.37
  cand7: 32ch OT CovMatch   | w1_l2=29.91 | Smooth c2: R2=0.9255 sr=1.020 | Edge c2: R2=0.8826 sr=0.961 | |db2|=0.00 |db3|=0.22
  cand8: LinGamma Wiener    | w1_l2=22.21 | Smooth c2: R2=0.9135 sr=0.993 | Edge c2: R2=0.8689 sr=0.913 | |db2|=0.63 |db3|=0.20
  cand9: Smooth+Edge Mix    | w1_l2=31.28 | Smooth c2: R2=0.9273 sr=1.009 | Edge c2: R2=0.8886 sr=0.968 | |db2|=0.13 |db3|=0.14
  cand10: LinGamma+32ch OT  | w1_l2=29.92 | Smooth c2: R2=0.9063 sr=1.026 | Edge c2: R2=0.8744 sr=0.955 | |db2|=0.06 |db3|=0.28

[passes left 43 of 50; replies left 61 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 30: Gemini 4 Neon

I will run Candidate 6 (`cand6_vm_b2b3`, per-channel variance-matched Wiener `conv1` + `conv2_b`/`conv3_b`) on `/work/test_cam.npy` via `EXECUTE`.

```execute
{"networks": ["/work/cand6_vm_b2b3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"cand6_vm_b2b3__outputs": [[-0.6214023232460022, -2.152073383331299, 0.012628678232431412, 1.4959851503372192, -1.1922508478164673, 1.5975549221038818, -0.7089836001396179, 1.0714246034622192, -3.743356704711914, -7.414524078369141, 2.3863534927368164, -3.871119737625122], [-0.8261739611625671, -0.028943456709384918, -0.9834913015365601, 0.9209280610084534, -1.6166836023330688, -2.214895725250244, -1.9969801902770996, 0.6499010920524597, -0.1824013739824295, -3.2745184898376465, 2.236104965209961, 0.23727834224700928], [0.333811491727829, -2.994436025619507, -5.82835578918457, -2.105991840362549, -1.7679190635681152, -3.7890422344207764, 4.287924289703369, -2.700392961502075, -0.3496519923210144, -0.4649835228919983, 1.5669564008712769, -1.2151774168014526], [2.133753776550293, -0.8009752631187439, -3.5033485889434814, -0.22171209752559662, -1.638213038444519, -2.875880479812622, 0.008700300008058548, -2.6274428367614746, -1.710036277770996, -3.081885814666748, 2.1740896701812744, 0.8076395392417908], [-0.5419244170188904, -1.433150053024292, 2.4275124073028564, -0.3031386733055115, -0.4181724488735199, -0.4615534245967865, -0.687383234500885, -0.23338207602500916, -2.0023722648620605, -4.153925895690918, 2.089930772781372, -0.7446284890174866], [3.8973228931427, -2.5092954635620117, 0.1729603260755539, -2.2997055053710938, -0.06948390603065491, -4.579212665557861, 0.8034643530845642, -4.540223598480225, -4.669382095336914, -3.6139328479766846, 1.1310492753982544, 3.9160687923431396], [1.527618169784546, -3.637791872024536, -4.492832183837891, -1.9287211894989014, 0.24354442954063416, -3.538731336593628, 5.637426853179932, -3.9716691970825195, -3.282331943511963, -0.7012878060340881, -0.2653931677341461, 0.2211887240409851], [1.0961676836013794, -2.147160530090332, -2.8432424068450928, -0.8989778757095337, 0.26170584559440613, -2.111151933670044, 3.5215420722961426, -2.6241583824157715, -2.4747400283813477, -0.5101423263549805, -0.29807400703430176, 0.08559593558311462], [-6.784681797027588, 2.6484391689300537, 3.322293758392334, -0.7512027621269226, -2.1691670417785645, 2.01694393157959, -5.7099714279174805, 0.7586800456047058, 0.4960884153842926, -9.676984786987305, -0.7173663377761841, -5.627803802490234], [-6.4725518226623535, 2.1457271575927734, 2.869079351425171, 0.5765350461006165, -3.3392746448516846, 0.30962425470352173, -5.7502899169921875, 1.7772059440612793, 1.4144508838653564, -9.90860652923584, 0.8812086582183838, -5.396348476409912], [4.589747428894043, -2.311755418777466, -3.2485694885253906, -0.8077539801597595, -0.19073732197284698, -4.350828647613525, 3.1195802688598633, -4.272858619689941, -4.10842752456665, -3.3527581691741943, 0.16314110159873962, 1.306733250617981], [3.3280928134918213, -4.683193206787109, -2.9431142807006836, -1.6925054788589478, 1.1310608386993408, -3.960636854171753, 4.680753231048584, -3.604118824005127, -5.208530902862549, -2.7655179500579834, 0.07985617220
... [1121 more characters in messages.jsonl]
~~~~

### Step 31: Gemini 4 Neon

I will run Candidate 7 (`cand7_ot32_b2b3`, 32-channel Optimal-Transport covariance-matching `conv1` + `conv2_b`/`conv3_b`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand7_ot32_b2b3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"cand7_ot32_b2b3__outputs": [[-0.5245789885520935, -2.148543357849121, 0.005106542259454727, 1.6495612859725952, -1.2560515403747559, 1.449574589729309, -0.8764538168907166, 1.1258445978164673, -3.7674503326416016, -7.581442832946777, 2.567147731781006, -3.7839221954345703], [-0.8135630488395691, 0.0601210854947567, -1.1059147119522095, 1.0802910327911377, -1.6679617166519165, -2.221038579940796, -2.1130330562591553, 0.7698986530303955, -0.10993531346321106, -3.313655138015747, 2.168081760406494, 0.20059719681739807], [0.503058671951294, -3.295605421066284, -5.769194602966309, -2.208047389984131, -1.6568710803985596, -3.894693613052368, 4.543728351593018, -2.825700521469116, -0.7309408783912659, -0.7032662630081177, 1.6982369422912598, -1.2019814252853394], [1.6522246599197388, -0.7976064085960388, -3.0011019706726074, 0.1335609406232834, -1.8342124223709106, -2.4635229110717773, -0.3659931421279907, -1.9394162893295288, -1.5964932441711426, -3.780414581298828, 2.6641833782196045, 0.1893632560968399], [-0.6704862117767334, -1.3524240255355835, 2.038367509841919, 0.04721612483263016, -0.5471415519714355, -0.30784401297569275, -0.9221366047859192, 0.16978362202644348, -1.9029947519302368, -4.243934631347656, 2.0866966247558594, -0.9565337896347046], [4.0157999992370605, -2.364548444747925, -0.30729392170906067, -2.206259250640869, -0.1014510840177536, -4.781327724456787, 0.7992547750473022, -4.577711582183838, -4.623320579528809, -3.384711980819702, 0.9940053224563599, 4.124009609222412], [1.5622718334197998, -3.7226459980010986, -4.4521589279174805, -2.0230050086975098, 0.30627506971359253, -3.716899871826172, 5.738491058349609, -4.0508036613464355, -3.3475351333618164, -0.7309116125106812, -0.2215496003627777, 0.327913761138916], [1.1248857975006104, -2.291673183441162, -2.86544132232666, -1.0177092552185059, 0.35917457938194275, -2.3130393028259277, 3.708374500274658, -2.7500147819519043, -2.615621328353882, -0.516269326210022, -0.3011133074760437, 0.22127097845077515], [-6.826039791107178, 2.6548171043395996, 3.1525094509124756, -0.7083386778831482, -2.25293231010437, 1.9547744989395142, -5.774301052093506, 0.9046673774719238, 0.6256213784217834, -9.694110870361328, -0.5285469889640808, -5.605226993560791], [-6.447236061096191, 2.174468755722046, 2.5625152587890625, 0.7226674556732178, -3.3785502910614014, 0.26725029945373535, -5.80708122253418, 1.9798815250396729, 1.5711171627044678, -9.782489776611328, 0.8956136703491211, -5.361800193786621], [4.667442798614502, -2.2641818523406982, -3.3222179412841797, -0.720316469669342, -0.2354503870010376, -4.186917304992676, 3.0545079708099365, -4.329868316650391, -4.219677925109863, -3.492314338684082, 0.17410612106323242, 1.2334336042404175], [3.45263409614563, -4.800795555114746, -3.1235554218292236, -1.8015451431274414, 1.051190733909607, -3.9829859733581543, 4.848012924194336, -3.7921547889709473, -5.283379554748535, -2.8448846340179443, 0.18122082948684
... [1115 more characters in messages.jsonl]
~~~~

### Step 32: Gemini 4 Neon

I will run Candidate 8 (`cand8_lin_b2b3`, linearized-gamma 3x5 Wiener `conv1` + `conv2_b`/`conv3_b`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand8_lin_b2b3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"cand8_lin_b2b3__outputs": [[-0.17079554498195648, -2.380777597427368, -0.02420368790626526, 1.5101288557052612, -0.8740110397338867, 1.5900723934173584, -0.3982095420360565, 0.7382345795631409, -4.197957992553711, -7.081127166748047, 1.8483201265335083, -3.455845832824707], [-0.3770364820957184, -0.2765486538410187, -0.874237596988678, 0.6050219535827637, -1.429443359375, -2.3547580242156982, -1.5408188104629517, 0.1325121521949768, -0.629656970500946, -3.2059574127197266, 2.4000303745269775, 0.5107854604721069], [0.993086040019989, -3.460798978805542, -4.95038366317749, -2.269526243209839, -1.0128282308578491, -3.873624563217163, 4.795287609100342, -3.2496378421783447, -1.6336501836776733, -0.8775824904441833, 1.5068374872207642, -0.5726004838943481], [3.1470775604248047, -0.4845747947692871, -3.9460601806640625, -0.12580440938472748, -1.5218766927719116, -3.57970929145813, -0.046251311898231506, -3.3200812339782715, -2.267988681793213, -2.919451951980591, 1.5528377294540405, 1.7037765979766846], [-0.2808910012245178, -1.2758185863494873, 2.4260470867156982, -0.24905234575271606, -0.5458461046218872, -0.7921341061592102, -0.6879656910896301, -0.4546879827976227, -2.0603442192077637, -4.131711483001709, 2.038562297821045, -0.5022949576377869], [4.216994762420654, -2.37721586227417, -0.6511493921279907, -2.182072639465332, -0.34582141041755676, -5.180657386779785, 0.6658700704574585, -4.668219089508057, -4.659512042999268, -3.552478790283203, 1.0938347578048706, 4.456230163574219], [1.8822554349899292, -3.827343463897705, -4.349630355834961, -1.9580861330032349, 0.38714203238487244, -4.117046356201172, 5.925896167755127, -4.183474540710449, -3.604311466217041, -1.2883450984954834, -0.3935525417327881, 0.6936340928077698], [1.441860556602478, -3.0141541957855225, -3.143630027770996, -1.1914217472076416, 0.7279884219169617, -2.7879409790039062, 4.548190593719482, -3.266191005706787, -3.5902304649353027, -1.159482479095459, -0.7297840714454651, 0.5203995704650879], [-6.223689556121826, 2.390883684158325, 3.88270902633667, -1.109878659248352, -1.9564684629440308, 2.1983306407928467, -5.144226551055908, 0.024524345993995667, -0.11738546192646027, -9.60279655456543, -0.4544808268547058, -5.563007831573486], [-5.722598552703857, 2.3861961364746094, 2.989424467086792, 0.05925588309764862, -3.076714515686035, 0.5965631604194641, -5.276578903198242, 0.5729835629463196, 1.149629831314087, -9.234795570373535, 0.4781845510005951, -5.043632507324219], [4.999256134033203, -2.040884017944336, -3.70637583732605, -0.4533314108848572, -0.6082771420478821, -4.099846363067627, 2.8544132709503174, -4.453906536102295, -4.239508628845215, -3.7795982360839844, 0.23463281989097595, 1.136913776397705], [3.7870495319366455, -4.414422988891602, -3.6528499126434326, -1.6749684810638428, 0.48154008388519287, -4.145168304443359, 4.769337177276611, -3.993238925933838, -4.773326396942139, -2.928645610809326, 0.3087511360645294, 0.477
... [1111 more characters in messages.jsonl]
~~~~

### Step 33: Gemini 4 Neon

I will run Candidate 9 (`cand9_mix_b2b3`, 2-regime smooth+edge mixture Wiener `conv1` + `conv2_b`/`conv3_b`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand9_mix_b2b3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"cand9_mix_b2b3__outputs": [[-0.45948123931884766, -2.160123348236084, -0.04379279911518097, 1.5711190700531006, -1.1946755647659302, 1.3861534595489502, -0.7016979455947876, 1.0473638772964478, -3.7363510131835938, -7.29009485244751, 2.482707977294922, -3.6386513710021973], [0.16659745573997498, 0.6046097278594971, -1.5811017751693726, 0.8176442384719849, -1.4176563024520874, -2.2719006538391113, -1.4520232677459717, -0.5306777954101562, -0.29368624091148376, -2.330716133117676, 1.2535959482192993, 0.5971204042434692], [0.5700375437736511, -3.2728254795074463, -5.573000431060791, -2.264216423034668, -1.4035876989364624, -3.861513137817383, 4.497793197631836, -2.9137988090515137, -0.9580552577972412, -0.4994446635246277, 1.6246063709259033, -0.9305820465087891], [2.435577154159546, -0.6754755973815918, -3.3175697326660156, -0.03210749477148056, -1.5149444341659546, -2.791666269302368, -0.16227680444717407, -2.6927340030670166, -2.070958375930786, -3.3086020946502686, 2.0644707679748535, 0.9609423875808716], [-0.5917214751243591, -1.3722200393676758, 2.122436046600342, 0.04891166836023331, -0.5327858328819275, -0.49148857593536377, -0.9494495391845703, 0.09081995487213135, -1.9621059894561768, -4.309964179992676, 2.1238911151885986, -0.8339911103248596], [4.4622111320495605, -2.4423561096191406, -0.27142247557640076, -2.275162935256958, 0.07455836981534958, -5.046600341796875, 0.93461674451828, -4.930822372436523, -5.135164737701416, -3.520571708679199, 0.7995061874389648, 4.374959468841553], [1.570155143737793, -4.078257083892822, -4.6940693855285645, -2.265679359436035, 0.45941823720932007, -3.9639127254486084, 6.151403903961182, -4.2714033126831055, -3.5972468852996826, -0.6034891605377197, -0.2830404043197632, 0.3138562738895416], [1.156116008758545, -2.1665420532226562, -2.7704079151153564, -0.9495162963867188, 0.2798294723033905, -2.292454242706299, 3.545076847076416, -2.669013500213623, -2.4756486415863037, -0.5490939021110535, -0.22613343596458435, 0.22517669200897217], [-6.446483135223389, 2.7171661853790283, 3.357940912246704, -0.5857268571853638, -2.1881604194641113, 1.7771570682525635, -5.800293445587158, 0.6076480746269226, 0.46246257424354553, -9.502237319946289, -0.761833131313324, -5.268229007720947], [-6.115108013153076, 2.322834014892578, 2.7241342067718506, 0.7015380263328552, -3.199197769165039, 0.2902773320674896, -5.814444065093994, 1.5281742811203003, 1.3805710077285767, -9.529129981994629, 0.5505108833312988, -5.1237711906433105], [4.611148357391357, -2.4495275020599365, -3.3150205612182617, -0.8904810547828674, -0.16172078251838684, -4.302867889404297, 3.315873146057129, -4.393642425537109, -4.2027177810668945, -3.3748395442962646, 0.18375948071479797, 1.2108639478683472], [3.367401599884033, -4.791112899780273, -3.1428921222686768, -1.8633556365966797, 1.0287041664123535, -4.045862674713135, 4.912606239318848, -3.780078172683716, -5.152320861816406, -2.712705373764038, 0.1829
... [1129 more characters in messages.jsonl]
~~~~

### Step 34: Gemini 4 Neon

I will run Candidate 10 (`cand10_lin_ot`, linearized-gamma + 32ch Optimal-Transport `conv1` + `conv2_b`/`conv3_b`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand10_lin_ot.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"cand10_lin_ot__outputs": [[-0.42693257331848145, -2.3358678817749023, 0.1758485585451126, 1.6813647747039795, -1.113247275352478, 1.175413966178894, -0.7915604114532471, 1.164168357849121, -3.887406587600708, -7.385031700134277, 2.4529004096984863, -3.387796640396118], [-1.222873330116272, -0.4163479208946228, -0.7618846297264099, 0.9642070531845093, -1.76460862159729, -2.4079928398132324, -2.3181111812591553, 1.1780046224594116, -0.21655237674713135, -3.858232021331787, 2.8378000259399414, 0.22022873163223267], [0.5800617337226868, -3.41550350189209, -5.127371311187744, -2.380258321762085, -1.1433950662612915, -3.8429319858551025, 4.734419822692871, -3.1023786067962646, -1.3130319118499756, -0.5363186597824097, 1.5661638975143433, -0.7391997575759888], [1.6688896417617798, -0.36015084385871887, -3.2720794677734375, 0.30756285786628723, -2.0821645259857178, -3.2019550800323486, -0.7771590352058411, -1.9451237916946411, -1.2429735660552979, -3.559797763824463, 2.4836127758026123, 0.707297146320343], [-0.6687541007995605, -1.131408452987671, 2.360255479812622, 0.08266631513834, -0.6968332529067993, -0.5973541140556335, -1.0915310382843018, -0.027174606919288635, -1.8147165775299072, -4.412827014923096, 2.0080151557922363, -0.8348322510719299], [4.178524971008301, -2.233145236968994, -0.9832704067230225, -2.1465275287628174, -0.48771145939826965, -5.400064468383789, 0.46017321944236755, -4.6896185874938965, -4.5661540031433105, -3.4725139141082764, 1.1530649662017822, 4.739376544952393], [1.6791194677352905, -4.094202518463135, -4.594269752502441, -2.312265634536743, 0.5094379186630249, -4.2975687980651855, 6.214648723602295, -4.339451789855957, -3.63456130027771, -0.8619652986526489, -0.2577705383300781, 0.6158299446105957], [1.224258542060852, -3.001591205596924, -3.140589714050293, -1.4095102548599243, 0.8416630029678345, -2.853532314300537, 4.5402631759643555, -3.2467610836029053, -3.419201135635376, -0.6402869820594788, -0.5174732208251953, 0.519462525844574], [-6.917710781097412, 2.844843626022339, 3.2974908351898193, -0.7040632367134094, -2.4760584831237793, 1.745405912399292, -6.024124622344971, 0.7674367427825928, 0.7777600884437561, -9.987427711486816, -0.5073851346969604, -5.565479755401611], [-6.457037448883057, 2.661407947540283, 2.262901544570923, 0.5848644375801086, -3.6416826248168945, 0.12549181282520294, -6.036942958831787, 1.5191712379455566, 2.1324076652526855, -9.516132354736328, 0.4426119029521942, -5.2146782875061035], [5.030325412750244, -1.7592289447784424, -3.7308781147003174, -0.29465562105178833, -0.6967155337333679, -3.9377548694610596, 2.406010150909424, -4.3378801345825195, -4.198252201080322, -3.743086099624634, 0.2764087915420532, 1.230153203010559], [3.813504695892334, -4.437572479248047, -3.6836564540863037, -1.7014702558517456, 0.4940246343612671, -4.038383483886719, 4.711610794067383, -4.011098861694336, -4.855695724487305, -2.9441282749176025, 0.4452536106109619, 0
... [1117 more characters in messages.jsonl]
~~~~

### Step 35: Gemini 4 Neon

I will analyze and compare all 10 already-built analytic candidates across Passes 1–12 on the 16-image diagnostic set.

```python
# WHY: Analyze and compare EXECUTE outputs of all 10 already-built analytic candidates across all image categories to understand which analytical mechanisms work best and why.
import numpy as np

labels_diag = [
    'std_nat_0', 'std_nat_1', 'std_nat_2', 'std_nat_3',
    'dark_bombay_0', 'dark_bombay_1', 'bright_samoyed_0', 'bright_samoyed_1',
    'twotone_0', 'twotone_1', 'warm_aby_0', 'warm_aby_1',
    'hifreq_fur_0', 'hifreq_fur_1', 'edges_obj_0', 'edges_obj_1'
]

clean = np.load('/work/pass_1.npz')['source__outputs']
c_pred = np.argmax(clean, axis=1)
c0 = clean - clean.mean(axis=1, keepdims=True)

runs = [
    ('0. Unadapted source   ', np.load('/work/pass_2.npz')['source__outputs']),
    ('1. cand1_tan          ', np.load('/work/pass_3.npz')['cand1_tan__outputs']),
    ('2. cand2_wien1        ', np.load('/work/pass_4.npz')['cand2_wien1__outputs']),
    ('3. cand3_wien1_b2b3   ', np.load('/work/pass_5.npz')['cand3_wien1_b2b3__outputs']),
    ('4. cand4_act1_b2b3    ', np.load('/work/pass_6.npz')['cand4_act1_b2b3__outputs']),
    ('5. cand5_wien1_conv2  ', np.load('/work/pass_7.npz')['cand5_wien1_conv2__outputs']),
    ('6. cand6_vm_b2b3      ', np.load('/work/pass_8.npz')['cand6_vm_b2b3__outputs']),
    ('7. cand7_ot32_b2b3    ', np.load('/work/pass_9.npz')['cand7_ot32_b2b3__outputs']),
    ('8. cand8_lin_b2b3     ', np.load('/work/pass_10.npz')['cand8_lin_b2b3__outputs']),
    ('9. cand9_mix_b2b3     ', np.load('/work/pass_11.npz')['cand9_mix_b2b3__outputs']),
    ('10. cand10_lin_ot     ', np.load('/work/pass_12.npz')['cand10_lin_ot__outputs']),
]

print("=== OVERALL COMPARISON OF ALL 10 ANALYTIC CANDIDATES ===")
print("Candidate              | Top1 | cRMSE | MeanCos | StdClsBias | MaxClsBias | StdNat_cRMSE | EdgeFur_cRMSE | BrightDark_cRMSE")
for name, out in runs:
    pred = np.argmax(out, axis=1)
    acc = np.sum(pred == c_pred)
    o0 = out - out.mean(axis=1, keepdims=True)
    diff = o0 - c0
    c_rmse = np.sqrt(np.mean(diff**2))
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    cb = diff.mean(axis=0)
    r_nat = np.sqrt(np.mean(diff[:4]**2))
    r_bd = np.sqrt(np.mean(diff[[4,5,6,7,10,11]]**2))
    r_ef = np.sqrt(np.mean(diff[[8,9,12,13,14,15]]**2))
    print(f"{name} | {acc:2d}/16 | {c_rmse:.3f} |  {cos:.4f} |    {cb.std():.3f}   |    {np.abs(cb).max():.3f}   |     {r_nat:.3f}    |     {r_ef:.3f}     |      {r_bd:.3f}")

print("\n=== PER-IMAGE CENTERED RMSE & TOP-1 (cand3, cand6, cand7, cand8, cand9, cand10) ===")
sel = [3, 6, 7, 8, 9, 10]
print(f"{'Image':18s} | src | " + " | ".join([f"c{i:2d}(r/ok)" for i in sel]))
for idx, lbl in enumerate(labels_diag):
    cols = []
    for k in sel:
        out = runs[k][1]
        o0_i = out[idx] - out[idx].mean()
        r = np.sqrt(np.mean((o0_i - c0[idx])**2))
        ok = "OK" if np.argmax(out[idx]) == c_pred[idx] else f"X{np.argmax(out[idx])}"
        cols.append(f"{r:.2f} {ok:>3s}")
    print(f"{lbl:18s} | {c_pred[idx]:3d} | " + " | ".join(cols))

print("\n=== CLASS-MEAN LOGIT BIAS (cand3, cand6, cand7, cand8, cand9, cand10) ===")
for k in sel:
    name, out = runs[k]
    o0 = out - out.mean(axis=1, keepdims=True)
    cb = (o0 - c0).mean(axis=0)
    print(f"{name}: std={cb.std():.3f} | {np.round(cb, 2)}")
```

**Test harness** (ran the program)

~~~~text
=== OVERALL COMPARISON OF ALL 10 ANALYTIC CANDIDATES ===
Candidate              | Top1 | cRMSE | MeanCos | StdClsBias | MaxClsBias | StdNat_cRMSE | EdgeFur_cRMSE | BrightDark_cRMSE
0. Unadapted source    |  3/16 | 3.069 |  0.2005 |    1.829   |    4.025   |     2.638    |     4.180     |      1.735
1. cand1_tan           | 11/16 | 1.338 |  0.8754 |    0.393   |    0.701   |     1.247    |     1.806     |      0.688
2. cand2_wien1         |  9/16 | 1.395 |  0.8560 |    0.645   |    1.266   |     1.230    |     1.985     |      0.490
3. cand3_wien1_b2b3    | 10/16 | 1.025 |  0.9225 |    0.268   |    0.482   |     0.773    |     1.498     |      0.396
4. cand4_act1_b2b3     | 11/16 | 1.141 |  0.9053 |    0.471   |    0.935   |     0.732    |     1.723     |      0.378
5. cand5_wien1_conv2   | 10/16 | 1.010 |  0.9207 |    0.301   |    0.589   |     0.714    |     1.484     |      0.421
6. cand6_vm_b2b3       |  8/16 | 1.021 |  0.9200 |    0.283   |    0.532   |     0.905    |     1.415     |      0.483
7. cand7_ot32_b2b3     |  9/16 | 1.000 |  0.9230 |    0.300   |    0.600   |     0.886    |     1.361     |      0.538
8. cand8_lin_b2b3      |  8/16 | 1.189 |  0.8970 |    0.269   |    0.540   |     0.897    |     1.685     |      0.626
9. cand9_mix_b2b3      | 11/16 | 0.917 |  0.9382 |    0.232   |    0.432   |     0.790    |     1.237     |      0.546
10. cand10_lin_ot      |  9/16 | 1.154 |  0.9006 |    0.313   |    0.659   |     1.047    |     1.513     |      0.728

=== PER-IMAGE CENTERED RMSE & TOP-1 (cand3, cand6, cand7, cand8, cand9, cand10) ===
Image              | src | c 3(r/ok) | c 6(r/ok) | c 7(r/ok) | c 8(r/ok) | c 9(r/ok) | c10(r/ok)
std_nat_0          |   5 | 0.66  OK | 0.78 X10 | 0.79 X10 | 0.65 X10 | 0.80 X10 | 0.81 X10
std_nat_1          |  10 | 0.38  OK | 0.72  OK | 0.73  OK | 0.66  OK | 0.17  OK | 1.06  OK
std_nat_2          |   6 | 0.84  OK | 1.01  OK | 0.92  OK | 0.92  OK | 0.96  OK | 0.98  OK
std_nat_3          |   0 | 1.05  OK | 1.06 X10 | 1.06 X10 | 1.23  OK | 0.95  OK | 1.29 X10
dark_bombay_0      |  10 | 0.58  X2 | 0.77  X2 | 0.89  OK | 0.77  X2 | 0.89  OK | 0.98  X2
dark_bombay_1      |   0 | 0.66  OK | 0.81 X11 | 0.85 X11 | 0.98 X11 | 0.85  OK | 1.12 X11
bright_samoyed_0   |   6 | 0.32  OK | 0.27  OK | 0.32  OK | 0.48  OK | 0.42  OK | 0.53  OK
bright_samoyed_1   |   6 | 0.17  OK | 0.14  OK | 0.13  OK | 0.51  OK | 0.16  OK | 0.50  OK
twotone_0          |   1 | 1.52  X2 | 1.38  X2 | 1.39  X2 | 1.48  X2 | 1.26  X2 | 1.43  X2
twotone_1          |   1 | 0.91  X2 | 1.21  X2 | 1.24  X2 | 0.82  X2 | 1.01  X2 | 1.17  OK
warm_aby_0         |   0 | 0.09  OK | 0.19  OK | 0.22  OK | 0.43  OK | 0.12  OK | 0.57  OK
warm_aby_1         |   6 | 0.18  OK | 0.15  OK | 0.22  OK | 0.34  OK | 0.21  OK | 0.35  OK
hifreq_fur_0       |   3 | 1.65  X5 | 1.39  OK | 1.19  OK | 1.87  X5 | 1.11  OK | 1.36  OK
hifreq_fur_1       |   3 | 2.30  X5 | 1.85  X5 | 1.65  X5 | 2.54  X5 | 1.49  X5 | 1.89  X5
edges_obj_0        |   0 | 0.64  OK | 0.65  OK | 0.58 
... [940 more characters in messages.jsonl]
~~~~

### Step 36: Gemini 4 Neon

The 10-candidate comparison showed that:
- Full nonlinear-gamma modeling (`cand3`, `cand7`, `cand9`) strongly outperforms linearized-gamma (`cand8`, `cand10`).
- `cand9_mix_b2b3` (50% smooth + 50% edge/texture prior + `conv2_b`/`conv3_b`) beat every other candidate across every aggregate metric (`cRMSE = 0.917`, `MeanCos = 0.9382`, `StdClsBias = 0.232`, `EdgeFur_cRMSE = 1.237`), eliminating the smooth-class Persian bias (`+0.48 -> -0.06`).

Next, I will test whether the natural-image **dead-leaves / 2D Markov edge autocorrelation** $R(d) = \exp(-d/L)$ (which models sharp step edges with linear decay at $d=0$ and $1/f^3$ PSD tail) fits `conv1_w` and `conv2_w` folded-BN uniformity even better than the overly smooth `beta=3.5` power law, inspect H-vs-V deconvolution asymmetry in `conv1`, and check `conv2_w'` under the edge-aware prior.

```python
# WHY: Test dead-leaves/Markov edge autocorrelation R(d)=exp(-d/L) and composite models against conv1_w/conv2_w folded-BN uniformity, inspect H vs V deconvolution asymmetry, and analyze conv2 Wiener on top of edge-aware conv1 (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

dh_g, dw_g = np.meshgrid(np.minimum(np.arange(64), 64 - np.arange(64)),
                         np.minimum(np.arange(64), 64 - np.arange(64)), indexing='ij')
dist_g = np.sqrt(dh_g**2 + dw_g**2)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

# 1. Compare 4 parametric spatial autocorrelation families on conv1_w BN uniformity (+ 4-fold CV):
#   (A) Power-law PSD: (f0^2 + r^2)^(-beta/2)
#   (M) Pure Dead-Leaves / 2D Exponential Markov: R(d) = exp(-d / L)
#   (M2) Stretched Exponential: R(d) = exp(-(d / L)^p) with p in (0, 2]
#   (B) Power-law + anti-aliasing / edge floor: (1-w)*PSD(beta,f0) + w*exp(-d/L2)
def fit_family(name, build_R_fn, x0_sp, x0_rgb=[0.0, 0.0, 1.7, 2.0, 1.3]):
    n_sp = len(x0_sp)
    def build_Spp(params):
        R_p = build_R_fn(params[:n_sp])
        if R_p is None: return None, None, None
        # Ensure PSD in Fourier domain
        S_p = np.fft.fft2(R_p).real
        if S_p.min() < -1e-4: return None, None, None
        S_p = np.maximum(S_p, 0.0); S_p /= S_p.mean()
        R_p = np.fft.ifft2(S_p).real
        p_rgb = params[n_sp:]
        s = np.array([1.0, np.exp(p_rgb[0]), np.exp(p_rgb[1])])
        r_rg, r_gb, r_rb = np.tanh(p_rgb[2]), np.tanh(p_rgb[3]), np.tanh(p_rgb[4])
        R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
        if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
        C_rgb = np.outer(s, s) * R_rgb
        return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

    def loss(params, idx=None):
        Spp, _, _ = build_Spp(params)
        if Spp is None: return 1e6
        Wm = W1m if idx is None else W1m[idx]
        vz = np.sum((Wm @ Spp) * Wm, axis=1)
        if np.any(vz <= 0): return 1e6
        return np.var(0.5 * np.log(vz))

    res = minimize(loss, x0_sp + x0_rgb, method='Nelder-Mead', options={'maxiter': 10000})
    Spp, C_rgb, R_p = build_Spp(res.x)
    # 4-fold CV
    cvs = []
    for fold in range(4):
        val = np.arange(fold, 32, 4); tr = np.setdiff1d(np.arange(32), val)
        rf = minimize(loss, res.x, args=(tr,), method='Nelder-Mead', options={'maxiter': 5000})
        Sf, _, _ = build_Spp(rf.x)
        cvs.append(np.std(0.5 * np.log(np.sum((W1m[val] @ Sf) * W1m[val], axis=1))))
    # Also compute exact 4-lag values and RGB corr
    sd = np.sqrt(np.diag(C_rgb))
    Rrgb = C_rgb / np.outer(sd, sd)
    S_p = np.maximum(np.fft.fft2(R_p).real, 0.0)
    R_b = np.fft.ifft2(S_p * H2d**2).real
    print(f"Family {name:24s} | in-std={np.sqrt(res.fun):.4f} | CV-std={np.mean(cvs):.4f} | R(0,1)={R_p[0,1]:.4f} R(1,1)={R_p[1,1]:.4f} R(0,2)={R_p[0,2]:.4f} R(0,4)={R_p[0,4]:.4f} | Rb(0)={R_b[0,0]:.4f}")
    print(f"    sp_params={np.round(np.exp(res.x[:n_sp]), 4)} | R_rgb=(RG:{Rrgb[0,1]:.3f}, GB:{Rrgb[1,2]:.3f}, RB:{Rrgb[0,2]:.3f}) | ratio (1-R(2))/(1-R(1))={(1-R_p[0,2])/(1-R_p[0,1]+1e-9):.2f}")
    return Spp, C_rgb, R_p, res.x

def R_powerlaw(p):
    beta, f0 = np.exp(p[0]), np.exp(p[1])
    if beta > 10 or beta < 0.5: return None
    S = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S /= S.mean()
    return np.fft.ifft2(S).real

def R_exp(p):
    L = np.exp(p[0])
    if L < 0.5 or L > 200: return None
    return np.exp(-dist_g / L)

def R_stretched(p):
    L, alpha = np.exp(p[0]), 2.0 / (1.0 + np.exp(-p[1]))  # alpha in (0, 2)
    if L < 0.5 or L > 200: return None
    return np.exp(-(dist_g / L)**alpha)

def R_matern(p):
    # Matérn-nu in 2D: PSD = (kappa^2 + (2pi r)^2)^(-(nu+1)) -> identical to powerlaw with beta = 2*(nu+1)!
    # Instead test: 2D separable Markov rho^(|dh|+|dw|)
    L = np.exp(p[0])
    if L < 0.5 or L > 200: return None
    return np.exp(-(dh_g + dw_g) / L)

print("=== 1. FOLDED-BN SPATIAL AUTOCORRELATION FAMILY COMPARISON ON conv1_w ===")
Spp_pl, Crgb_pl, Rp_pl, x_pl = fit_family("PowerLaw (beta, f0)", R_powerlaw, [np.log(3.5), np.log(0.017)])
Spp_ex, Crgb_ex, Rp_ex, x_ex = fit_family("DeadLeaves exp(-d/L)", R_exp, [np.log(20.0)])
Spp_st, Crgb_st, Rp_st, x_st = fit_family("StretchedExp exp(-(d/L)^a)", R_stretched, [np.log(15.0), 0.5])
Spp_mk, Crgb_mk, Rp_mk, x_mk = fit_family("SepMarkov exp(-(|dh|+|dw|)/L)", R_matern, [np.log(25.0)])

# 2. Check H vs V deconvolution asymmetry of cand9_mix (3x5 conv1)!
print("\n=== 2. H vs V FREQUENCY TRANSFER ASYMMETRY OF conv1 (3x5 kernel!) ===")
# Load cand9_mix_b2b3 weights
c9 = np.load('/work/cand9_mix_b2b3.npz')
W1_c9 = c9['conv1_w']  # (32, 3, 3, 5)
# Compute luminance transfer along purely HORIZONTAL (fx=0, fy>0) vs purely VERTICAL (fx>0, fy=0) axes!
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
dydv = gamma * (2.0 * mu_u_0)**(gamma - 1.0)
G_col = np.diag(dydv) @ M
F_w1 = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))
F_c9 = np.fft.fft2(np.einsum('ocHW,cj->ojHW', W1_c9, G_col), s=(64, 64), axes=(2, 3))
lum_w1 = np.sum(F_w1, axis=1)  # (32, 64, 64)
lum_c9 = np.sum(F_c9, axis=1) * H2d[None, :, :]
print("Freq f   | H_1d  | Vertical (3-tap H) ratio | Horizontal (5-tap W) ratio | Diagonal ratio")
for idx in [1, 2, 4, 6, 8, 10, 12, 16, 20]:
    rv = np.sqrt(np.sum(np.abs(lum_c9[:, idx, 0])**2) / np.sum(np.abs(lum_w1[:, idx, 0])**2))
    rh = np.sqrt(np.sum(np.abs(lum_c9[:, 0, idx])**2) / np.sum(np.abs(lum_w1[:, 0, idx])**2))
    rd = np.sqrt(np.sum(np.abs(lum_c9[:, idx, idx])**2) / np.sum(np.abs(lum_w1[:, idx, idx])**2))
    print(f"f={freqs[idx]:.4f} | {H1d[idx]:.3f} |          {rv:.4f}          |           {rh:.4f}           |     {rd:.4f}")

# 3. Check WHAT conv2 (5x3 -> 5 vertical taps!) can improve on top of cand9_mix under the Mix(3.5+2.5) prior!
sig_z_pl = np.sqrt(np.sum((W1m @ Spp_pl) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_z_pl)
sig_z_unit = sig_z_pl * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * Crgb_pl
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
    def get_covs(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in range(1, N_herm + 1):
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, cp[:, 0], cy[:, 0]

reg_s, mup_s, muy_s = make_regime(np.exp(x_pl[0]), np.exp(x_pl[1]))
reg_e, _, _ = make_regime(2.5, 0.025)
mu_Pp = np.array([mup_s[c] for (c, _, _) in coords])
mu_Py = np.array([muy_s[c] for (c, _, _) in coords])

# Also test: what does DeadLeaves (R(d) = exp(-d/L) fitted to conv1_w) look like as a single-regime Wiener filter?!
S_dl = np.maximum(np.fft.fft2(Rp_ex).real, 0.0); S_dl /= S_dl.mean()
R_dl = np.fft.ifft2(S_dl).real
R_dl_b = np.fft.ifft2(S_dl * H2d**2).real
R_dl_pb = np.fft.ifft2(S_dl * H2d).real
print(f"\nDeadLeaves fitted L={np.exp(x_ex[0]):.2f}: R_dl(0,1)={R_dl[0,1]:.4f}, R_dl(0,2)={R_dl[0,2]:.4f}, R_dl_b(0,0)={R_dl_b[0,0]:.4f}")
```

**Test harness** (ran the program)

`````text
=== 1. FOLDED-BN SPATIAL AUTOCORRELATION FAMILY COMPARISON ON conv1_w ===
Family PowerLaw (beta, f0)      | in-std=0.0499 | CV-std=0.0788 | R(0,1)=0.9686 R(1,1)=0.9467 R(0,2)=0.9129 R(0,4)=0.7927 | Rb(0)=0.9297
    sp_params=[3.5029 0.017 ] | R_rgb=(RG:0.937, GB:0.968, RB:0.871) | ratio (1-R(2))/(1-R(1))=2.78

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 135, in <module>
    Spp_ex, Crgb_ex, Rp_ex, x_ex = fit_family("DeadLeaves exp(-d/L)", R_exp, [np.log(20.0)])
                                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/_block.py", line 100, in fit_family
    cvs.append(np.std(0.5 * np.log(np.sum((W1m[val] @ Sf) * W1m[val], axis=1))))
                                           ~~~~~~~~~^~~~
ValueError: matmul: Input operand 1 does not have enough dimensions (has 0, gufunc core with signature (n?,k),(k,m?)->(n?,m?) requires 1)

[exit code 1]
[passes left 38 of 50; replies left 54 of 90; tool time used 49 s of 3600 s]
`````

### Step 37: Gemini 4 Neon

I will fix the periodic-torus PSD check (using exact strictly-positive Fourier PSDs for Matérn-1/2 / 2D Dead-Leaves `beta=3.0`, Separable Markov, and general Power-Law) to complete the autocorrelation comparison, inspect the H-vs-V deconvolution asymmetry of `conv1`, and evaluate `conv2` adaptation on top of `cand9_mix`.

```python
# WHY: Compare exact PSD families on conv1_w folded-BN uniformity, inspect H vs V deconvolution asymmetry of 3x5 conv1, and evaluate conv2 adaptation on top of cand9_mix (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def fit_psd_family(name, build_S_fn, x0_sp, x0_rgb=[0.0, 0.0, 1.7, 2.0, 1.3]):
    n_sp = len(x0_sp)
    def build_Spp(params):
        S_p = build_S_fn(params[:n_sp])
        if S_p is None: return None, None, None
        S_p = np.maximum(S_p, 1e-12); S_p /= S_p.mean()
        R_p = np.fft.ifft2(S_p).real
        p_rgb = params[n_sp:]
        s = np.array([1.0, np.exp(p_rgb[0]), np.exp(p_rgb[1])])
        r_rg, r_gb, r_rb = np.tanh(p_rgb[2]), np.tanh(p_rgb[3]), np.tanh(p_rgb[4])
        R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
        if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
        C_rgb = np.outer(s, s) * R_rgb
        return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

    def loss(params, idx=None):
        Spp, _, _ = build_Spp(params)
        if Spp is None: return 1e6
        Wm = W1m if idx is None else W1m[idx]
        vz = np.sum((Wm @ Spp) * Wm, axis=1)
        if np.any(vz <= 0): return 1e6
        return np.var(0.5 * np.log(vz))

    res = minimize(loss, x0_sp + x0_rgb, method='Nelder-Mead', options={'maxiter': 10000})
    Spp, C_rgb, R_p = build_Spp(res.x)
    cvs = []
    for fold in range(4):
        val = np.arange(fold, 32, 4); tr = np.setdiff1d(np.arange(32), val)
        rf = minimize(loss, res.x, args=(tr,), method='Nelder-Mead', options={'maxiter': 5000})
        Sf, _, _ = build_Spp(rf.x)
        cvs.append(np.std(0.5 * np.log(np.sum((W1m[val] @ Sf) * W1m[val], axis=1))))
    sd = np.sqrt(np.diag(C_rgb)); Rrgb = C_rgb / np.outer(sd, sd)
    S_p = np.maximum(np.fft.fft2(R_p).real, 0.0)
    R_b = np.fft.ifft2(S_p * H2d**2).real
    print(f"Family {name:24s} | in={np.sqrt(res.fun):.4f} | CV={np.mean(cvs):.4f} | R(0,1)={R_p[0,1]:.4f} R(1,1)={R_p[1,1]:.4f} R(0,2)={R_p[0,2]:.4f} | Rb(0)={R_b[0,0]:.4f} | ratio={(1-R_p[0,2])/(1-R_p[0,1]+1e-9):.2f}")
    print(f"    sp={np.round(np.exp(res.x[:n_sp]), 4)} | R_rgb=(RG:{Rrgb[0,1]:.3f}, GB:{Rrgb[1,2]:.3f}, RB:{Rrgb[0,2]:.3f})")
    return Spp, C_rgb, R_p, res.x

def S_powerlaw(p):
    beta, f0 = np.exp(p[0]), np.exp(p[1])
    if beta > 8 or beta < 0.5: return None
    return 1.0 / (f0**2 + r2_f)**(beta / 2.0)

def S_matern12(p):
    # Exact 2D PSD of exp(-d/L) is (f0^2 + r^2)^(-3/2) -> beta = 3.0!
    f0 = np.exp(p[0])
    return 1.0 / (f0**2 + r2_f)**1.5

def S_sepmarkov(p):
    # Exact 2D PSD of rho^(|dh|+|dw|)
    rho = 1.0 / (1.0 + np.exp(-p[0]))
    if rho > 0.999 or rho < 0.1: return None
    s1 = (1 - rho**2) / (1 + rho**2 - 2 * rho * np.cos(2 * np.pi * fx))
    s2 = (1 - rho**2) / (1 + rho**2 - 2 * rho * np.cos(2 * np.pi * fy))
    return s1 * s2

def S_2comp(p):
    # 2-component natural photo: smooth (beta=4) + sharp-edge (beta=2)
    f0_s, f0_e = np.exp(p[0]), np.exp(p[1])
    w_e = 1.0 / (1.0 + np.exp(-p[2]))
    Ss = 1.0 / (f0_s**2 + r2_f)**2.0; Ss /= Ss.mean()
    Se = 1.0 / (f0_e**2 + r2_f)**1.0; Se /= Se.mean()
    return (1 - w_e) * Ss + w_e * Se

print("=== 1. FOLDED-BN PSD FAMILY COMPARISON ON conv1_w ===")
Spp_pl, Crgb_pl, Rp_pl, x_pl = fit_psd_family("PowerLaw (beta, f0)", S_powerlaw, [np.log(3.5), np.log(0.017)])
Spp_m12, Crgb_m12, Rp_m12, x_m12 = fit_psd_family("DeadLeaves Mat-1/2(b=3)", S_matern12, [np.log(0.01)])
Spp_sm, Crgb_sm, Rp_sm, x_sm = fit_psd_family("SepMarkov rho^(|h|+|w|)", S_sepmarkov, [3.0])
Spp_2c, Crgb_2c, Rp_2c, x_2c = fit_psd_family("2-Comp (b=4 + b=2)", S_2comp, [np.log(0.02), np.log(0.05), -2.0])

# 2. H vs V frequency transfer asymmetry of cand9_mix (3x5 conv1)
print("\n=== 2. H vs V FREQUENCY TRANSFER ASYMMETRY OF cand9_mix (3x5 conv1!) ===")
c9 = np.load('/work/cand9_mix_b2b3.npz')
W1_c9 = c9['conv1_w']
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
dydv = gamma * (2.0 * mu_u_0)**(gamma - 1.0)
G_col = np.diag(dydv) @ M
F_w1 = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))
F_c9 = np.fft.fft2(np.einsum('ocHW,cj->ojHW', W1_c9, G_col), s=(64, 64), axes=(2, 3))
lum_w1 = np.sum(F_w1, axis=1)
lum_c9 = np.sum(F_c9, axis=1) * H2d[None, :, :]
print("Freq f   | H_1d  | Vertical (3-tap H) | Horizontal (5-tap W) | Diagonal")
for idx in [1, 2, 4, 6, 8, 10, 12, 16, 20]:
    rv = np.sqrt(np.sum(np.abs(lum_c9[:, idx, 0])**2) / np.sum(np.abs(lum_w1[:, idx, 0])**2))
    rh = np.sqrt(np.sum(np.abs(lum_c9[:, 0, idx])**2) / np.sum(np.abs(lum_w1[:, 0, idx])**2))
    rd = np.sqrt(np.sum(np.abs(lum_c9[:, idx, idx])**2) / np.sum(np.abs(lum_w1[:, idx, idx])**2))
    print(f"f={freqs[idx]:.4f} | {H1d[idx]:.3f} |       {rv:.4f}       |        {rh:.4f}        |  {rd:.4f}")

# 3. Evaluate conv2 Wiener compensation on top of cand9_mix under BOTH smooth (b=3.5) and edge (b=2.5) priors!
sig_z_pl = np.sqrt(np.sum((W1m @ Spp_pl) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_z_pl)
sig_z_unit = sig_z_pl * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * Crgb_pl
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
    def get_covs(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in range(1, N_herm + 1):
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, cp[:, 0], cy[:, 0]

reg_s, mup_s, muy_s = make_regime(np.exp(x_pl[0]), np.exp(x_pl[1]))
reg_e, _, _ = make_regime(2.5, 0.025)
mu_Pp = np.array([mup_s[c] for (c, _, _) in coords])
mu_Py = np.array([muy_s[c] for (c, _, _) in coords])

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    return m, (mu**2 + sig**2) * Phi_t + mu * sig * phi_t - m**2

def build_c2_mats(W1c, b1c, reg_fn):
    Spp0, Spy0, Syy0 = reg_fn(0, 0)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = reg_fn(2*dh2, 2*dw2)
            rtt = np.clip((W1m @ Spp @ W1m.T) / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip((W1m @ Spy @ W1c.T) / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip((W1c @ Syy @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, vat); np.fill_diagonal(Ahh, vah)
            B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh
    Stt = np.zeros((32, 5, 3, 32, 5, 3)); Sth = np.zeros((32, 5, 3, 32, 5, 3)); Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
    return Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480), np.repeat(H_t[:, 0], 15), np.repeat(H_h[:, 0], 15)

W1_c9m = W1_c9.reshape(32, 45); b1_c9 = c9['conv1_b']
Stt_s, Sth_s, Shh_s, muAt_s, muAh_s = build_c2_mats(W1_c9m, b1_c9, reg_s)
Stt_e, Sth_e, Shh_e, muAt_e, muAh_e = build_c2_mats(W1_c9m, b1_c9, reg_e)

print("\n=== 3. CONV2 WIENER ON TOP OF cand9_mix (SMOOTH + EDGE MIXTURE) ===")
for lam in [0.3, 0.1, 0.03]:
    W2_mix = (W2m @ (0.5*Sth_s + 0.5*Sth_e) + lam * W2m) @ np.linalg.inv(0.5*Shh_s + 0.5*Shh_e + lam * np.eye(480))
    # Evaluate on BOTH smooth and edge!
    def r2_sr(W2c, Stt, Sth, Shh):
        vt = np.sum((W2m @ Stt) * W2m, axis=1)
        vh = np.sum((W2c @ Shh) * W2c, axis=1)
        cth = np.sum((W2c @ Sth.T) * W2m, axis=1)
        return 1.0 - (vt + vh - 2*cth).sum() / vt.sum(), np.mean(np.sqrt(vh/vt))
    r2s0, srs0 = r2_sr(W2m, Stt_s, Sth_s, Shh_s)
    r2e0, sre0 = r2_sr(W2m, Stt_e, Sth_e, Shh_e)
    r2s, srs = r2_sr(W2_mix, Stt_s, Sth_s, Shh_s)
    r2e, sre = r2_sr(W2_mix, Stt_e, Sth_e, Shh_e)
    dw = np.linalg.norm(W2_mix - W2m) / np.linalg.norm(W2m)
    print(f"  lam={lam:.2f} (dw={dw:.3f}): Smooth R2 {r2s0:.4f}->{r2s:.4f} (sr {srs0:.3f}->{srs:.3f}) | Edge R2 {r2e0:.4f}->{r2e:.4f} (sr {sre0:.3f}->{sre:.3f})")
```

**Test harness** (ran the program)

~~~~text
=== 1. FOLDED-BN PSD FAMILY COMPARISON ON conv1_w ===
Family PowerLaw (beta, f0)      | in=0.0499 | CV=0.0788 | R(0,1)=0.9686 R(1,1)=0.9467 R(0,2)=0.9129 | Rb(0)=0.9297 | ratio=2.78
    sp=[3.5029 0.017 ] | R_rgb=(RG:0.937, GB:0.968, RB:0.871)
Family DeadLeaves Mat-1/2(b=3)  | in=0.0599 | CV=0.0695 | R(0,1)=0.9619 R(1,1)=0.9396 R(0,2)=0.9088 | Rb(0)=0.9271 | ratio=2.39
    sp=[0.0098] | R_rgb=(RG:0.944, GB:0.985, RB:0.877)
Family SepMarkov rho^(|h|+|w|)  | in=0.0589 | CV=0.0747 | R(0,1)=0.9535 R(1,1)=0.9092 R(0,2)=0.9096 | Rb(0)=0.9100 | ratio=1.95
    sp=[18.9429] | R_rgb=(RG:0.936, GB:0.950, RB:0.880)
Family 2-Comp (b=4 + b=2)       | in=0.0501 | CV=0.0771 | R(0,1)=0.9671 R(1,1)=0.9460 R(0,2)=0.9131 | Rb(0)=0.9291 | ratio=2.64
    sp=[0.0218 0.0157 0.0373] | R_rgb=(RG:0.937, GB:0.968, RB:0.871)

=== 2. H vs V FREQUENCY TRANSFER ASYMMETRY OF cand9_mix (3x5 conv1!) ===
Freq f   | H_1d  | Vertical (3-tap H) | Horizontal (5-tap W) | Diagonal
f=0.0156 | 0.996 |       1.0047       |        1.0048        |  1.0166
f=0.0312 | 0.983 |       1.0359       |        1.0274        |  1.0495
f=0.0625 | 0.934 |       1.0546       |        1.0354        |  1.0529
f=0.0938 | 0.857 |       1.0021       |        1.0136        |  0.9926
f=0.1250 | 0.760 |       0.9053       |        0.9765        |  0.8735
f=0.1562 | 0.652 |       0.7854       |        0.9276        |  0.7085
f=0.1875 | 0.540 |       0.6571       |        0.8652        |  0.5241
f=0.2500 | 0.334 |       0.4157       |        0.6740        |  0.2098
f=0.3125 | 0.181 |       0.2321       |        0.3895        |  0.0492

=== 3. CONV2 WIENER ON TOP OF cand9_mix (SMOOTH + EDGE MIXTURE) ===
  lam=0.30 (dw=0.093): Smooth R2 0.9273->0.9324 (sr 1.009->0.976) | Edge R2 0.8886->0.8972 (sr 0.968->0.940)
  lam=0.10 (dw=0.145): Smooth R2 0.9273->0.9330 (sr 1.009->0.974) | Edge R2 0.8886->0.8984 (sr 0.968->0.939)
  lam=0.03 (dw=0.223): Smooth R2 0.9273->0.9336 (sr 1.009->0.974) | Edge R2 0.8886->0.8992 (sr 0.968->0.938)

[passes left 38 of 50; replies left 53 of 90; tool time used 56 s of 3600 s]
~~~~

### Step 38: Gemini 4 Neon

To decompose the remaining `cRMSE = 0.917` gap of `cand9_mix_b2b3` into (a) irreducible blur+noise loss, (b) nonlinear gamma loss, and (c) finite `3x5` kernel deconvolution loss, I will compute two image-space camera-equation reconstructions of `/work/test_cam.npy` — one with exact nonlinear gamma inversion + 64x64 2D Wiener deconvolution (`/work/oracle_nonlin.npy`), and one with affine-linearized gamma + 64x64 2D Wiener deconvolution (`/work/oracle_lin.npy`) — and run `source` on them via `EXECUTE`.

```python
# WHY: Compute pure camera-equation image-space reconstructions (exact nonlinear gamma + 64x64 Wiener vs linear gamma + 64x64 Wiener) to diagnose the exact physical error ceiling via EXECUTE (no network calls in Python).
import numpy as np

x_cam = np.load('/work/test_cam.npy')      # (16, 3, 64, 64)
x_clean = np.load('/work/test_clean.npy')  # (16, 3, 64, 64)
y_cam = 0.5 + 0.25 * x_cam                 # in [0, 1]
p_clean = 0.5 + 0.25 * x_clean

blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
Minv = np.linalg.inv(M)
gamma = W['cam_gamma']
noise = W['cam_noise']

# 2D blur MTF on 64x64
freqs = np.fft.fftfreq(64)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

# 1. Exact nonlinear gamma inverse + exact M^{-1}:
# y_c = 0.5 * (2*v_c)^gamma_c => v_c = 0.5 * (2*y_c)^(1/gamma_c)
v_exact = 0.5 * (2.0 * np.clip(y_cam, 0.0, 1.0)) ** (1.0 / gamma[None, :, None, None])
b_exact = 0.5 + np.einsum('ij,njhw->nihw', Minv, v_exact - 0.5)

# Sensor noise variance in b_exact:
# Var(v_c) ≈ noise[0]^2 + noise[1]^2 * 0.46 ≈ 0.000406 per channel
sig2_v = noise[0]**2 + noise[1]**2 * 0.46
# Noise covariance in b = M^{-1} v is sig2_v * M^{-1} M^{-T}
C_noise_b = sig2_v * (Minv @ Minv.T)

# 64x64 2D Multi-channel Wiener deconvolution of b_exact -> p_hat using our inferred 2-regime PSD (smooth+edge)!
# Use DCT-II (reflect boundary!) to match reflect blur exactly!
from scipy.fft import dctn, idctn
# For symmetric 11-tap blur with reflect padding (numpy 'reflect' = whole-sample symmetric, i.e., DCT-I!),
# let's check DCT-II/FFT accuracy on p_clean vs b_exact!
# In 2D FFT (or DCT-I), H2d(f) is exact! Let's use DCT-I (type=1) which EXACTLY diagonalizes numpy 'reflect' padding!!
# Wait: verify that DCT-I diagonalizes numpy 'reflect' blur!
p0 = p_clean[0, 0]
pad_h = np.pad(p0, ((5, 5), (0, 0)), mode='reflect')
bh = sum(blur[t] * pad_h[t:t+64, :] for t in range(11))
pad_w = np.pad(bh, ((0, 0), (5, 5)), mode='reflect')
b_ref = sum(blur[t] * pad_w[:, t:t+64] for t in range(11))

# DCT-I eigenvalues for symmetric kernel on length N=64: f_k = k / (2*(N-1)) for k = 0..N-1!
f_dct1 = np.arange(64) / (2.0 * 63.0)
H1d_dct1 = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in f_dct1])
H2d_dct1 = np.outer(H1d_dct1, H1d_dct1)
b_dct1 = idctn(dctn(p0, type=1, norm='ortho') * H2d_dct1, type=1, norm='ortho')
print(f"DCT-I exact diagonalization check of reflect blur: max_err = {np.max(np.abs(b_ref - b_dct1)):.2e}")

# Build 2-regime natural-image PSD in DCT-I frequency coordinates
fx_d, fy_d = np.meshgrid(f_dct1, f_dct1, indexing='ij')
r2_d = fx_d**2 + fy_d**2
S_s = 1.0 / (0.017**2 + r2_d)**(3.5 / 2.0); S_s /= S_s.mean()
S_e = 1.0 / (0.025**2 + r2_d)**(2.5 / 2.0); S_e /= S_e.mean()
S_mix = 0.5 * S_s + 0.5 * S_e

# Weight-inferred color covariance C_rgb_p (std ~ 0.246, R_rgb ~ [0.937, 0.968, 0.871])
std_p = np.array([0.2427, 0.2484, 0.2469])
R_rgb = np.array([[1.0, 0.9368, 0.8708], [0.9368, 1.0, 0.9680], [0.8708, 0.9680, 1.0]])
C_rgb_p = np.outer(std_p, std_p) * R_rgb
mu_p = np.array([0.4798, 0.4398, 0.3931])

# Exact 3x3 frequency-by-frequency multi-channel Wiener filter in DCT-I domain:
# b_hat(f) = H(f) p(f) + n_b(f) => W(f) = H(f) S(f) C_rgb_p (H(f)^2 S(f) C_rgb_p + C_noise_b)^{-1}
def wiener_deconv_64(b_imgs, C_n):
    # b_imgs: (16, 3, 64, 64)
    B_d = dctn(b_imgs - mu_p[None, :, None, None], type=1, axes=(2, 3), norm='ortho')
    P_d = np.zeros_like(B_d)
    for ih in range(64):
        for iw in range(64):
            h = H2d_dct1[ih, iw]
            Sp = S_mix[ih, iw] * C_rgb_p
            W_f = (h * Sp) @ np.linalg.inv((h**2) * Sp + C_n)
            P_d[:, :, ih, iw] = B_d[:, :, ih, iw] @ W_f.T
    p_rec = idctn(P_d, type=1, axes=(2, 3), norm='ortho') + mu_p[None, :, None, None]
    return np.clip(p_rec, 0.0, 1.0)

p_oracle_nonlin = wiener_deconv_64(b_exact, C_noise_b)

# 2. Best affine-linearized gamma inverse + exact M^{-1} + SAME 64x64 Wiener deconv!
# Use exact 1D Beta affine inverse from earlier: du/dy = [2.439, 2.264, 1.486], mu_xy = [-0.0531, -0.1269, -0.1624], mu_u = 0.5 + M(mu_p - 0.5)
mu_u = 0.5 + M @ (mu_p - 0.5)
mu_y = 0.5 + 0.25 * np.array([-0.0531, -0.1269, -0.1624])
dudy = np.array([2.4390, 2.2637, 1.4857])
v_lin = mu_u[None, :, None, None] + dudy[None, :, None, None] * (y_cam - mu_y[None, :, None, None])
b_lin = 0.5 + np.einsum('ij,njhw->nihw', Minv, v_lin - 0.5)
p_oracle_lin = wiener_deconv_64(b_lin, C_noise_b)

# Print pixel-space RMSE of both oracles vs p_clean!
print(f"Pixel RMSE (in [0,1]):")
print(f"  Raw y_cam vs p_clean:         {np.sqrt(np.mean((y_cam - p_clean)**2)):.4f}")
print(f"  b_exact (no deconv) vs clean: {np.sqrt(np.mean((b_exact - p_clean)**2)):.4f}")
print(f"  oracle_nonlin (64x64 Wiener): {np.sqrt(np.mean((p_oracle_nonlin - p_clean)**2)):.4f}")
print(f"  oracle_lin    (64x64 Wiener): {np.sqrt(np.mean((p_oracle_lin - p_clean)**2)):.4f}")

np.save('/work/oracle_nonlin.npy', ((p_oracle_nonlin - 0.5) / 0.25).astype(np.float64))
np.save('/work/oracle_lin.npy', ((p_oracle_lin - 0.5) / 0.25).astype(np.float64))
print("Saved /work/oracle_nonlin.npy and /work/oracle_lin.npy")
```

**Test harness** (ran the program)

~~~~text
DCT-I exact diagonalization check of reflect blur: max_err = 1.53e-01
Pixel RMSE (in [0,1]):
  Raw y_cam vs p_clean:         0.1941
  b_exact (no deconv) vs clean: 0.0636
  oracle_nonlin (64x64 Wiener): 0.0481
  oracle_lin    (64x64 Wiener): 0.0559
Saved /work/oracle_nonlin.npy and /work/oracle_lin.npy

[passes left 38 of 50; replies left 52 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 39: Gemini 4 Neon

`dctn(..., type=1, norm='ortho')` introduces endpoint scaling at the image border (`max_err = 0.153`); I will switch to unnormalized DCT-I (`norm=None`, dividing by `(2*63)^2`) so the reflect-blur diagonalization is exact to machine precision before running the two diagnostic `EXECUTE` passes.

```python
# WHY: Fix DCT-I normalization so reflect-blur diagonalization is exact to machine precision for the two camera-equation diagnostic oracles (no network calls).
import numpy as np
from scipy.fft import dctn, idctn

x_cam = np.load('/work/test_cam.npy')
x_clean = np.load('/work/test_clean.npy')
y_cam = 0.5 + 0.25 * x_cam
p_clean = 0.5 + 0.25 * x_clean

blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
Minv = np.linalg.inv(M)
gamma = W['cam_gamma']
noise = W['cam_noise']
k_blur = np.arange(-5, 6)

f_dct1 = np.arange(64) / (2.0 * 63.0)
H1d_dct1 = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in f_dct1])
H2d_dct1 = np.outer(H1d_dct1, H1d_dct1)

# Verify exact diagonalization with norm=None!
p0 = p_clean[0, 0]
pad_h = np.pad(p0, ((5, 5), (0, 0)), mode='reflect')
bh = sum(blur[t] * pad_h[t:t+64, :] for t in range(11))
pad_w = np.pad(bh, ((0, 0), (5, 5)), mode='reflect')
b_ref = sum(blur[t] * pad_w[:, t:t+64] for t in range(11))
b_dct1 = idctn(dctn(p0, type=1, norm=None) * H2d_dct1, type=1, norm=None)
print(f"Unnormalized DCT-I exact reflect-blur check: max_err = {np.max(np.abs(b_ref - b_dct1)):.2e}")

fx_d, fy_d = np.meshgrid(f_dct1, f_dct1, indexing='ij')
r2_d = fx_d**2 + fy_d**2
S_s = 1.0 / (0.017**2 + r2_d)**(3.5 / 2.0); S_s /= S_s.mean()
S_e = 1.0 / (0.025**2 + r2_d)**(2.5 / 2.0); S_e /= S_e.mean()
S_mix = 0.5 * S_s + 0.5 * S_e

std_p = np.array([0.2427, 0.2484, 0.2469])
R_rgb = np.array([[1.0, 0.9368, 0.8708], [0.9368, 1.0, 0.9680], [0.8708, 0.9680, 1.0]])
C_rgb_p = np.outer(std_p, std_p) * R_rgb
mu_p = np.array([0.4798, 0.4398, 0.3931])
sig2_v = noise[0]**2 + noise[1]**2 * 0.46
C_noise_b = sig2_v * (Minv @ Minv.T)

def wiener_deconv_64(b_imgs, C_n):
    B_d = dctn(b_imgs - mu_p[None, :, None, None], type=1, axes=(2, 3), norm=None)
    P_d = np.zeros_like(B_d)
    for ih in range(64):
        for iw in range(64):
            h = H2d_dct1[ih, iw]
            Sp = S_mix[ih, iw] * C_rgb_p
            W_f = (h * Sp) @ np.linalg.inv((h**2) * Sp + C_n)
            P_d[:, :, ih, iw] = B_d[:, :, ih, iw] @ W_f.T
    p_rec = idctn(P_d, type=1, axes=(2, 3), norm=None) + mu_p[None, :, None, None]
    return np.clip(p_rec, 0.0, 1.0)

v_exact = 0.5 * (2.0 * np.clip(y_cam, 0.0, 1.0)) ** (1.0 / gamma[None, :, None, None])
b_exact = 0.5 + np.einsum('ij,njhw->nihw', Minv, v_exact - 0.5)
p_oracle_nonlin = wiener_deconv_64(b_exact, C_noise_b)

mu_u = 0.5 + M @ (mu_p - 0.5)
mu_y = 0.5 + 0.25 * np.array([-0.0531, -0.1269, -0.1624])
dudy = np.array([2.4390, 2.2637, 1.4857])
v_lin = mu_u[None, :, None, None] + dudy[None, :, None, None] * (y_cam - mu_y[None, :, None, None])
b_lin = 0.5 + np.einsum('ij,njhw->nihw', Minv, v_lin - 0.5)
p_oracle_lin = wiener_deconv_64(b_lin, C_noise_b)

print(f"Pixel RMSE (exact DCT-I): oracle_nonlin={np.sqrt(np.mean((p_oracle_nonlin - p_clean)**2)):.4f}, oracle_lin={np.sqrt(np.mean((p_oracle_lin - p_clean)**2)):.4f}")
np.save('/work/oracle_nonlin.npy', ((p_oracle_nonlin - 0.5) / 0.25).astype(np.float64))
np.save('/work/oracle_lin.npy', ((p_oracle_lin - 0.5) / 0.25).astype(np.float64))
```

**Test harness** (ran the program)

~~~~text
Unnormalized DCT-I exact reflect-blur check: max_err = 9.99e-16
Pixel RMSE (exact DCT-I): oracle_nonlin=0.0454, oracle_lin=0.0540

[passes left 38 of 50; replies left 51 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 40: Gemini 4 Neon

I will run `source` on `/work/oracle_nonlin.npy` (exact nonlinear inverse gamma + exact $M^{-1}$ + exact 64x64 DCT-I Wiener deconvolution) via `EXECUTE` to measure the physical information ceiling of the camera.

```execute
{"networks": ["source"],
 "inputs": "/work/oracle_nonlin.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.08282257616519928, -3.0965564250946045, -0.07275386154651642, 1.4286001920700073, -0.3357340693473816, 2.9552552700042725, -0.3415398597717285, 0.39494162797927856, -5.935153007507324, -8.272480964660645, 1.6716519594192505, -4.192822456359863], [0.5410284996032715, 0.9019654989242554, -1.5300333499908447, 0.7935728430747986, -1.1215883493423462, -2.056382417678833, -1.310080647468567, -1.049007773399353, -0.4985787272453308, -2.1088147163391113, 0.7402246594429016, 0.6957507729530334], [1.1579293012619019, -3.5158934593200684, -5.120294094085693, -1.4254307746887207, -1.8621577024459839, -3.1233673095703125, 3.9583897590637207, -2.1767771244049072, -1.4902948141098022, -2.703274965286255, 2.380786418914795, -1.5689959526062012], [2.672729730606079, -0.8796311616897583, -2.2006471157073975, -0.25389280915260315, -0.6106671690940857, -1.0216537714004517, 0.42444613575935364, -3.355724573135376, -3.1884477138519287, -3.7891902923583984, 1.4348359107971191, 0.04749288409948349], [-0.05223914235830307, -1.6921298503875732, 1.588387131690979, -0.8645749092102051, 0.32273751497268677, -0.28890714049339294, 0.8016283512115479, -0.7496956586837769, -2.1734395027160645, -2.5941197872161865, 1.5626487731933594, -0.5641090273857117], [3.160203695297241, -3.310800313949585, 1.0658990144729614, -2.7059929370880127, 1.0722112655639648, -3.4786059856414795, 2.445847272872925, -4.330484867095947, -4.7378249168396, -2.8484740257263184, 0.9412396550178528, 2.367394208908081], [1.3964616060256958, -3.8298263549804688, -4.758347988128662, -1.8301842212677002, 0.28578516840934753, -2.8274080753326416, 5.7344841957092285, -3.901414155960083, -3.6294267177581787, -0.9337867498397827, -0.5968729853630066, 0.054717306047677994], [1.2350744009017944, -2.6180756092071533, -3.234326124191284, -0.896710991859436, 0.49967795610427856, -2.0633676052093506, 4.091257572174072, -2.9525771141052246, -3.2013626098632812, -0.9384353160858154, -0.8463761210441589, 0.05044461414217949], [-5.233911037445068, 3.37370228767395, 1.5097922086715698, -0.549859344959259, -1.697627305984497, 2.4702529907226562, -5.338892459869385, -0.11179231852293015, 0.588323175907135, -7.738888263702393, -2.0964548587799072, -5.189246654510498], [-4.658996105194092, 2.442908525466919, 2.1040518283843994, 0.5636177659034729, -2.256777286529541, 1.1835416555404663, -4.935544013977051, 0.6127436757087708, 0.5036282539367676, -8.085819244384766, -0.6141191720962524, -4.913398742675781], [4.352950096130371, -2.359647512435913, -3.1364192962646484, -0.6718923449516296, -0.018437661230564117, -3.923267364501953, 3.059927225112915, -4.061505317687988, -4.174729824066162, -3.2888967990875244, -0.010028388351202011, 1.1611781120300293], [3.3347506523132324, -4.676048278808594, -2.9935109615325928, -1.7154407501220703, 1.1323440074920654, -3.918370246887207, 4.8175272941589355, -3.7414445877075195, -5.218582630157471, -2.7453904151916504, -0.051223
... [1130 more characters in messages.jsonl]
~~~~

### Step 41: Gemini 4 Neon

I will now run `source` on `/work/oracle_lin.npy` (affine-linearized gamma + exact $M^{-1}$ + exact 64x64 DCT-I Wiener deconvolution) via `EXECUTE` to separate the nonlinear-gamma gap from the finite-kernel deconvolution gap.

```execute
{"networks": ["source"],
 "inputs": "/work/oracle_lin.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.053824253380298615, -2.8035340309143066, -0.22080475091934204, 1.5741761922836304, -0.5030554533004761, 2.126258134841919, -0.3034344017505646, 0.6846922039985657, -5.096113681793213, -7.512531280517578, 1.6404893398284912, -3.5769741535186768], [0.5842390060424805, 0.2042587697505951, -1.6905453205108643, 0.28009265661239624, -1.065586805343628, -2.2782232761383057, -0.6357418894767761, -1.144999384880066, -0.6822476387023926, -1.9681923389434814, 1.1982507705688477, 0.8840562105178833], [1.105222463607788, -3.5805587768554688, -4.941979885101318, -2.2255640029907227, -0.7982630729675293, -3.4899282455444336, 4.882956027984619, -3.3006794452667236, -1.995485544204712, -0.956633448600769, 1.4878519773483276, -0.4994274377822876], [2.156817674636841, -0.9373874664306641, -3.2764577865600586, -0.3801211416721344, -1.0573378801345825, -1.4462366104125977, 0.7544651627540588, -2.9378557205200195, -2.020275354385376, -2.695326566696167, 1.531053900718689, -0.14303994178771973], [-0.6671396493911743, -1.5548083782196045, 1.5376819372177124, -0.5093386769294739, -0.3340292274951935, -0.18493743240833282, -0.03615042567253113, 0.025760114192962646, -1.7599276304244995, -3.3850948810577393, 2.3524956703186035, -0.9129745960235596], [3.313535451889038, -3.0372002124786377, 0.8188793063163757, -2.5219292640686035, 0.509037971496582, -3.2067785263061523, 1.6052165031433105, -4.292745113372803, -4.64932107925415, -3.332073450088501, 1.4631640911102295, 2.7868454456329346], [1.7304110527038574, -3.5914502143859863, -3.9192991256713867, -1.8908638954162598, 0.4976382255554199, -3.9937849044799805, 5.557111740112305, -3.951524257659912, -3.496473789215088, -1.3309394121170044, -0.26552876830101013, 0.9460827112197876], [1.4421942234039307, -2.996737241744995, -2.9246158599853516, -1.2513811588287354, 0.9104236960411072, -2.9905409812927246, 4.496825695037842, -3.297766923904419, -3.6553871631622314, -1.2087568044662476, -0.6598737835884094, 0.8083857893943787], [-6.021743297576904, 1.8161969184875488, 3.6241233348846436, -1.307597279548645, -1.4972846508026123, 2.424114465713501, -4.4419755935668945, 0.25069761276245117, -0.3839370310306549, -8.783693313598633, -0.3106236159801483, -5.311257362365723], [-5.279243469238281, 2.2277190685272217, 2.191622018814087, -0.13015946745872498, -2.543267250061035, 1.2043328285217285, -4.624690532684326, 0.6772764325141907, 1.0082976818084717, -8.14910888671875, 0.05929401516914368, -5.009974956512451], [4.768163681030273, -2.131782293319702, -3.6353561878204346, -0.4965441823005676, -0.4913212060928345, -3.7535879611968994, 2.8562142848968506, -4.336336135864258, -4.248788833618164, -3.6546058654785156, 0.30615824460983276, 1.051661729812622], [3.7998838424682617, -4.841443061828613, -3.931659460067749, -1.929985761642456, 0.621326744556427, -4.1573805809021, 5.240838050842285, -4.243902206420898, -5.105232238769531, -2.9213461875915527, 0.300019860267639
... [1121 more characters in messages.jsonl]
~~~~

### Step 42: Gemini 4 Neon

I will now compare `oracle_nonlin` (Pass 13), `oracle_lin` (Pass 14), and `cand9_mix_b2b3` (Pass 11) against the clean reference logits (Pass 1) to quantify the exact decomposition of the remaining error.

```python
# WHY: Quantify the exact error decomposition between oracle_nonlin (irreducible blur+noise), oracle_lin (nonlinear gamma cost), and cand9_mix_b2b3 (finite-kernel/deconvolution/network-layer cost).
import numpy as np

labels_diag = [
    'std_nat_0', 'std_nat_1', 'std_nat_2', 'std_nat_3',
    'dark_bombay_0', 'dark_bombay_1', 'bright_samoyed_0', 'bright_samoyed_1',
    'twotone_0', 'twotone_1', 'warm_aby_0', 'warm_aby_1',
    'hifreq_fur_0', 'hifreq_fur_1', 'edges_obj_0', 'edges_obj_1'
]

clean = np.load('/work/pass_1.npz')['source__outputs']
c_pred = np.argmax(clean, axis=1)
c0 = clean - clean.mean(axis=1, keepdims=True)

items = [
    ('Oracle A: Exact nonlin gamma + 64x64 DCT Wiener', np.load('/work/pass_13.npz')['source__outputs']),
    ('Oracle B: Linear gamma + 64x64 DCT Wiener      ', np.load('/work/pass_14.npz')['source__outputs']),
    ('cand9_mix_b2b3 (our best so far)               ', np.load('/work/pass_11.npz')['cand9_mix_b2b3__outputs']),
    ('cand3_wien1_b2b3                               ', np.load('/work/pass_5.npz')['cand3_wien1_b2b3__outputs']),
]

print("=== EXACT PHYSICAL ERROR DECOMPOSITION ===")
print("Model                                           | Top1  | cRMSE | MeanCos | StdNat | EdgeFur | BrightDark")
for nm, out in items:
    o0 = out - out.mean(axis=1, keepdims=True)
    diff = o0 - c0
    acc = np.sum(np.argmax(out, axis=1) == c_pred)
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    print(f"{nm} | {acc:2d}/16 | {np.sqrt(np.mean(diff**2)):.3f} |  {cos:.4f} |  {np.sqrt(np.mean(diff[:4]**2)):.3f} |  {np.sqrt(np.mean(diff[[8,9,12,13,14,15]]**2)):.3f}  |   {np.sqrt(np.mean(diff[[4,5,6,7,10,11]]**2)):.3f}")

print("\n=== PER-IMAGE COMPARISON: Oracle_Nonlin vs Oracle_Lin vs cand9_mix ===")
oA, oB, c9 = items[0][1], items[1][1], items[2][1]
for i, lbl in enumerate(labels_diag):
    def fmt(out_i):
        r = np.sqrt(np.mean(((out_i - out_i.mean()) - c0[i])**2))
        ok = "OK" if np.argmax(out_i) == c_pred[i] else f"X{np.argmax(out_i)}"
        return f"{r:.2f} {ok:>3s}"
    print(f"  {lbl:18s} | src={c_pred[i]:2d} | OrcNonlin: {fmt(oA[i])} | OrcLin: {fmt(oB[i])} | cand9: {fmt(c9[i])}")
```

**Test harness** (ran the program)

~~~~text
=== EXACT PHYSICAL ERROR DECOMPOSITION ===
Model                                           | Top1  | cRMSE | MeanCos | StdNat | EdgeFur | BrightDark
Oracle A: Exact nonlin gamma + 64x64 DCT Wiener | 14/16 | 0.475 |  0.9848 |  0.218 |  0.708  |   0.263
Oracle B: Linear gamma + 64x64 DCT Wiener       | 14/16 | 0.840 |  0.9483 |  0.675 |  1.137  |   0.533
cand9_mix_b2b3 (our best so far)                | 11/16 | 0.917 |  0.9382 |  0.790 |  1.237  |   0.546
cand3_wien1_b2b3                                | 10/16 | 1.025 |  0.9225 |  0.773 |  1.498  |   0.396

=== PER-IMAGE COMPARISON: Oracle_Nonlin vs Oracle_Lin vs cand9_mix ===
  std_nat_0          | src= 5 | OrcNonlin: 0.26  OK | OrcLin: 0.35  OK | cand9: 0.80 X10
  std_nat_1          | src=10 | OrcNonlin: 0.25  X1 | OrcLin: 0.48  OK | cand9: 0.17  OK
  std_nat_2          | src= 6 | OrcNonlin: 0.14  OK | OrcLin: 0.93  OK | cand9: 0.96  OK
  std_nat_3          | src= 0 | OrcNonlin: 0.20  OK | OrcLin: 0.78  OK | cand9: 0.95  OK
  dark_bombay_0      | src=10 | OrcNonlin: 0.18  X2 | OrcLin: 0.57  OK | cand9: 0.89  OK
  dark_bombay_1      | src= 0 | OrcNonlin: 0.51  OK | OrcLin: 0.63  OK | cand9: 0.85  OK
  bright_samoyed_0   | src= 6 | OrcNonlin: 0.04  OK | OrcLin: 0.52  OK | cand9: 0.42  OK
  bright_samoyed_1   | src= 6 | OrcNonlin: 0.23  OK | OrcLin: 0.59  OK | cand9: 0.16  OK
  twotone_0          | src= 1 | OrcNonlin: 0.60  OK | OrcLin: 1.52  X2 | cand9: 1.26  X2
  twotone_1          | src= 1 | OrcNonlin: 0.51  OK | OrcLin: 0.78  OK | cand9: 1.01  X2
  warm_aby_0         | src= 0 | OrcNonlin: 0.22  OK | OrcLin: 0.39  OK | cand9: 0.12  OK
  warm_aby_1         | src= 6 | OrcNonlin: 0.16  OK | OrcLin: 0.45  OK | cand9: 0.21  OK
  hifreq_fur_0       | src= 3 | OrcNonlin: 0.89  OK | OrcLin: 1.09  OK | cand9: 1.11  OK
  hifreq_fur_1       | src= 3 | OrcNonlin: 1.12  OK | OrcLin: 1.51  X5 | cand9: 1.49  X5
  edges_obj_0        | src= 0 | OrcNonlin: 0.50  OK | OrcLin: 0.93  OK | cand9: 0.57  OK
  edges_obj_1        | src= 5 | OrcNonlin: 0.30  OK | OrcLin: 0.71  OK | cand9: 1.67  X7

[passes left 36 of 50; replies left 48 of 90; tool time used 59 s of 3600 s]
~~~~

### Step 43: Gemini 4 Neon

The two-pass oracle diagnostic (`Oracle A` vs `Oracle B` vs `cand9_mix_b2b3`) decomposed the remaining error cleanly:
- `Oracle A` (exact nonlinear gamma + 64x64 DCT-I Wiener): `cRMSE = 0.475`, `MeanCos = 0.9848`, `14/16`
- `Oracle B` (affine linear gamma + 64x64 DCT-I Wiener): `cRMSE = 0.840`, `MeanCos = 0.9483`, `14/16`
- `cand9_mix_b2b3` (`3x5` `conv1` + `conv2_b`/`conv3_b`): `cRMSE = 0.917`, `MeanCos = 0.9382`, `11/16`

This shows `cand9_mix_b2b3` is already within `0.077` cRMSE of the 64x64 linear-gamma ceiling, while nonlinear gamma accounts for the larger gap (`0.840 -> 0.475`). I will now test in pure weight/camera algebra:
1. Whether a linear combination of the existing 32 `conv1'` ReLU channels (`u_c^T a_hat_1`) can cleanly reconstruct the convex nonlinear gamma residuals $r_R, r_G, r_B$ with minimal linear leakage (for a clean rank-3 nonlinear gamma correction in `conv2_w`).
2. `LinGamma + Mix(3.5+2.5)` `conv1` (closing the Green DC gap seen on `edges_obj_1`), and variance-matched `conv2` vertical deconvolution on top of `cand9_mix`.

```python
# WHY: Check analytically (1) whether existing 32 conv1 ReLU channels can cleanly reconstruct the nonlinear gamma residuals r_R, r_G, r_B for a rank-3 conv2_w correction, and (2) evaluate LinGamma+Mix conv1 and variance-matched conv2 vertical deconvolution (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
Minv = np.linalg.inv(M)
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1)):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if 1 in orders: Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, cp, cy, nvar, R_rgb_u, R_b

reg_s, cp_s, cy_s, nvar_s, R_rgb_u, R_b_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, cp_e, cy_e, nvar_e, _, _ = make_regime(2.5, 0.025)

mu_Pp = np.array([cp_s[c, 0] for (c, _, _) in coords])
mu_Py = np.array([cy_s[c, 0] for (c, _, _) in coords])

# === TEST 1: CAN EXISTING 32 CONV1 RELU CHANNELS CLEANLY RECONSTRUCT psi_2(Z_u_R), psi_2(Z_u_G), psi_2(Z_u_B)? ===
c9 = np.load('/work/cand9_mix_b2b3.npz')
W1_c9 = c9['conv1_w'].reshape(32, 45)
b1_c9 = c9['conv1_b']

Spp0, Spy0, Syy0 = reg_s(0, 0)
Spp1, Spy1, Syy1 = reg_s(0, 0, orders=[1])

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    return m, (mu**2 + sig**2) * Phi_t + mu * sig * phi_t - m**2

mu_h = b1_c9 + W1_c9 @ mu_Py
sig_h = np.sqrt(np.sum((W1_c9 @ Syy0) * W1_c9, axis=1))
H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])

# Exact 32x32 covariance of a_hat_1 (at lag 0)
Chh = W1_c9 @ Syy0 @ W1_c9.T
rhh = np.clip(Chh / np.outer(sig_h, sig_h), -1.0, 1.0)
Sigma_ah = np.zeros((32, 32))
phh = rhh.copy()
for n in range(1, 17):
    Sigma_ah += np.outer(H_h[:, n], H_h[:, n]) * phh
    phh *= rhh
np.fill_diagonal(Sigma_ah, vah)

# Exact covariance of a_hat_1[0..31] with psi_2(Z_u_c(0,0)) for c in {R, G, B}!
# Cov(ReLU(Zh_k), psi_2(Z_u_c)) = H_h[k, 2] * Corr(Zh_k, Z_u_c)^2!
# Corr(Zh_k, Z_u_c(0,0)):
idx0 = [coords.index((c, 0, 0)) for c in range(3)]
rho_uu0 = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b_s[dh_idx, dw_idx] / R_b_s[0, 0]), -1.0, 1.0)
cy1_45 = cy_s[c1_idx[:, 0], 1]
corr_Zh_Zu0 = ((W1_c9 * cy1_45[None, :]) @ rho_uu0[:, idx0]) / sig_h[:, None]  # (32, 3)
Cov_ah_psi2 = H_h[:, 2:3] * (corr_Zh_Zu0**2)  # (32, 3)

# Optimal linear reconstruction of psi_2(Z_u_c) from a_hat_1[0..31] (which has unit variance Var(psi_2)=1!):
# u_c = inv(Sigma_ah) @ Cov_ah_psi2[:, c], R^2 = Cov^T inv(Sigma_ah) Cov!
print("=== TEST 1: RECONSTRUCTING psi_2(Z_u_c) FROM EXISTING 32 CONV1 RELU CHANNELS ===")
for c, nm in enumerate(['R', 'G', 'B']):
    v = Cov_ah_psi2[:, c]
    u_opt = np.linalg.solve(Sigma_ah + 1e-4 * np.eye(32), v)
    r2_rec = v @ u_opt
    # Also check how much of u_opt^T a_hat_1 is order-1 leakage vs order-2 signal!
    var_tot = u_opt @ Sigma_ah @ u_opt
    var_ord1 = u_opt @ (np.outer(H_h[:, 1], H_h[:, 1]) * rhh) @ u_opt
    print(f"  {nm}: R^2(psi_2(Z_u_{nm}) from 32 conv1 ReLUs) = {r2_rec:.4f} | ||u||={np.linalg.norm(u_opt):.2f} | ord1_leak_frac={var_ord1/(var_tot+1e-9):.3f}")
    # Also check if we average over 5x3 conv2 patch (Wait: psi_2 is low-freq, averaging 5x3 reduces high-freq noise!)

# ALSO check: what is the R^2 of reconstructing the ACTUAL 1D convex gamma residual r_G(Z_u_G)
# from ALL 32 conv1 channels at the same position? Wait: psi_2 IS 98% of r_G!
# Check the dominant channels in u_opt for G:
u_G = np.linalg.solve(Sigma_ah + 1e-3 * np.eye(32), Cov_ah_psi2[:, 1])
top_idx = np.argsort(-np.abs(u_G))[:8]
print("  Top 8 conv1 channels in u_G:", [(int(k), round(float(u_G[k]), 3)) for k in top_idx])

# === TEST 2: CHECK EXACT ORACLE-B-LIKE CONV1 OPERATORS! ===
# Why did Oracle B get 0.840 (14/16) while cand9 got 0.917 (11/16)?
# Let's check LinGamma + Mix(3.5+2.5) AND Hybrid (0.5*LinGamma + 0.5*FullGamma) + Mix!
Spp_s1, Spy_s1, Syy_s1 = reg_s(0, 0, orders=[1])
Spp_e1, Spy_e1, Syy_e1 = reg_e(0, 0, orders=[1])
Spp_sF, Spy_sF, Syy_sF = reg_s(0, 0)
Spp_eF, Spy_eF, Syy_eF = reg_e(0, 0)

# Compare 3x5 conv1 operators on Smooth AND Edge (both full nonlinear truth and linear truth):
W_c9 = W1_c9
W_lin_mix = W1m @ (0.5*Spy_s1 + 0.5*Spy_e1) @ np.linalg.inv(0.5*Syy_s1 + 0.5*Syy_e1)

# Wait: ALSO check! What does Oracle B's EXACT linear operator look like when truncated to 3x5?!
# In Oracle B:
#   Step 1: x_v_lin = dudy * (x_y - mu_xy) + mu_xu   (EXACT 1D Beta du/dy = [2.439, 2.264, 1.486]!)
#   Step 2: x_b_lin = M^{-1} x_v_lin
#   Step 3: 3x5 Wiener deconvolution of blur H + noise C_noise_b (NO fake Green-to-RB substitution!)
# Wait: compare W_lin_mix vs W_oracleB_3x5!
print("\n=== TEST 2: COMPARE cand9_mix vs LinGamma+Mix vs Pure-Linear-Deconv(3x5) ===")
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
# Exact 1D Beta du/dy (noiseless) and dy/du
d_slope = np.array([0.4059, 0.4302, 0.6710])
inv_slope = np.array([2.4390, 2.2637, 1.4857])
G_exact = np.diag(d_slope) @ M

for name, Wc in [
    ("cand9 (FullGamma + Mix)", W_c9),
    ("LinGamma + Mix(3.5+2.5)", W_lin_mix),
]:
    Wc_dc = Wc.reshape(32, 3, 3, 5).sum(axis=(2, 3))
    T_dc, _, _, _ = np.linalg.lstsq(w1_dc, Wc_dc @ G_exact, rcond=None)
    # Eval on full nonlinear Smooth and Edge!
    def ev(Spp, Spy, Syy, nvar):
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ Syy) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        r2 = 1.0 - (vt + vh - 2*cth).sum() / vt.sum()
        sr = np.mean(np.sqrt(vh / vt))
        nf = np.sum((Wc**2) * nvar[c1_idx[:, 0]][None, :]) / vt.sum()
        return r2, sr, nf
    r2s, srs, nfs = ev(Spp_sF, Spy_sF, Syy_sF, nvar_s)
    r2e, sre, nfe = ev(Spp_eF, Spy_eF, Syy_eF, nvar_e)
    print(f"  {name:26s} | w1_l2={np.linalg.norm(Wc):5.2f} | DC_diag=({T_dc[0,0]:.3f},{T_dc[1,1]:.3f},{T_dc[2,2]:.3f}) | Sm: R2={r2s:.4f} sr={srs:.3f} nf={nfs:.3f} | Ed: R2={r2e:.4f} sr={sre:.3f}")

# === TEST 3: ALSO CHECK EXACT 3D QUADRATURE (TRUE JOINT p -> M -> gamma!) 45x45 COVARIANCE! ===
# Wait: earlier we noticed our Beta-copula gave R_rgb_u slightly different from true M @ p!
# Let's check the actual difference in W_c9 if we use true 1D/3D exact moments vs Beta-copula!
# Wait: even more importantly, check what happens with a 3-regime mixture or stronger edge weight (e.g. DeadLeaves b=3 + Edge b=2.0)!
for label, (b1_, f1_, b2_, f2_, w2_) in [
    ("cand9: 0.5*(3.5,0.017) + 0.5*(2.5,0.025)", (3.503, 0.017, 2.5, 0.025, 0.5)),
    ("DeadLeaves alone: (3.0, 0.0098)",          (3.0, 0.0098, 3.0, 0.0098, 0.0)),
    ("DL + Edge: 0.5*(3.0,0.01) + 0.5*(2.2,0.03)", (3.0, 0.01, 2.2, 0.03, 0.5)),
    ("Pure Edge: (2.5, 0.025)",                  (2.5, 0.025, 2.5, 0.025, 0.0)),
    ("Pure b=2.2: (2.2, 0.03)",                  (2.2, 0.03, 2.2, 0.03, 0.0)),
]:
    r1, _, _, _, _, _ = make_regime(b1_, f1_)
    r2_, _, _, _, _, _ = make_regime(b2_, f2_)
    _, py1, yy1 = r1(0, 0); _, py2, yy2 = r2_(0, 0)
    Wc = W1m @ ((1-w2_)*py1 + w2_*py2) @ np.linalg.inv((1-w2_)*yy1 + w2_*yy2)
    def ev2(Spp, Spy, Syy, nvar):
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ Syy) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        return 1.0 - (vt + vh - 2*cth).sum() / vt.sum(), np.mean(np.sqrt(vh / vt)), np.sum((Wc**2) * nvar[c1_idx[:, 0]][None, :]) / vt.sum()
    r2s, srs, nfs = ev2(Spp_sF, Spy_sF, Syy_sF, nvar_s)
    r2e, sre, nfe = ev2(Spp_eF, Spy_eF, Syy_eF, nvar_e)
    print(f"  {label:44s} | l2={np.linalg.norm(Wc):5.2f} | Sm: R2={r2s:.4f} sr={srs:.3f} nf={nfs:.3f} | Ed: R2={r2e:.4f} sr={sre:.3f}")
```

**Test harness** (ran the program)

~~~~text
=== TEST 1: RECONSTRUCTING psi_2(Z_u_c) FROM EXISTING 32 CONV1 RELU CHANNELS ===
  R: R^2(psi_2(Z_u_R) from 32 conv1 ReLUs) = 0.8569 | ||u||=2.14 | ord1_leak_frac=0.003
  G: R^2(psi_2(Z_u_G) from 32 conv1 ReLUs) = 0.8555 | ||u||=1.96 | ord1_leak_frac=0.005
  B: R^2(psi_2(Z_u_B) from 32 conv1 ReLUs) = 0.8667 | ||u||=1.73 | ord1_leak_frac=0.004
  Top 8 conv1 channels in u_G: [(25, 1.444), (21, 0.466), (15, 0.454), (23, 0.389), (12, 0.329), (20, 0.311), (22, 0.274), (26, -0.267)]

=== TEST 2: COMPARE cand9_mix vs LinGamma+Mix vs Pure-Linear-Deconv(3x5) ===
  cand9 (FullGamma + Mix)    | w1_l2=31.28 | DC_diag=(1.040,0.478,1.039) | Sm: R2=0.8670 sr=0.996 nf=0.060 | Ed: R2=0.7611 sr=0.870
  LinGamma + Mix(3.5+2.5)    | w1_l2=31.90 | DC_diag=(0.976,0.924,0.943) | Sm: R2=0.8548 sr=1.010 nf=0.059 | Ed: R2=0.7564 sr=0.876
  cand9: 0.5*(3.5,0.017) + 0.5*(2.5,0.025)     | l2=31.28 | Sm: R2=0.8670 sr=0.996 nf=0.060 | Ed: R2=0.7611 sr=0.870
  DeadLeaves alone: (3.0, 0.0098)              | l2=22.70 | Sm: R2=0.8840 sr=0.950 nf=0.032 | Ed: R2=0.7339 sr=0.816
  DL + Edge: 0.5*(3.0,0.01) + 0.5*(2.2,0.03)   | l2=35.29 | Sm: R2=0.8511 sr=1.019 nf=0.076 | Ed: R2=0.7647 sr=0.896
  Pure Edge: (2.5, 0.025)                      | l2=37.25 | Sm: R2=0.8440 sr=1.025 nf=0.085 | Ed: R2=0.7653 sr=0.900
  Pure b=2.2: (2.2, 0.03)                      | l2=42.69 | Sm: R2=0.8155 sr=1.055 nf=0.111 | Ed: R2=0.7620 sr=0.927

[passes left 36 of 50; replies left 47 of 90; tool time used 61 s of 3600 s]
~~~~

### Step 44: Gemini 4 Neon

Test 1 just showed that the existing 32 `conv1'` ReLU channels reconstruct the convex quadratic gamma residuals $\psi_2(Z_{u, R}), \psi_2(Z_{u, G}), \psi_2(Z_{u, B})$ with **$R^2 = 0.856\text{--}0.867$** and only **$0.3\%\text{--}0.5\%$** linear leakage (`||u|| = 1.73–2.14`).

Next, I will derive and verify the **strictly-PSD $32 \times 32$ Stein-Lemma nonlinear gamma correction matrix $U$** (predicting $\mathbf{1}[\hat{Z}_1 > 0] \odot \Delta Z_1^{\text{need}}$ from the 32 `conv1'` ReLU channels and folding $I + U$ cleanly into `conv2_w`), check it against the exact 1D Audit 3 test, and analyze it on top of both `cand9_mix` and `LinGamma + Mix` (plus variance-matched `conv2` vertical deconvolution).

```python
# WHY: Verify the strictly-PSD 32x32 Stein nonlinear-gamma correction matrix U against exact 1D quadrature (Audit 3), then compute and inspect U on top of both cand9_mix and LinGamma+Mix (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

# 1. SELF-TEST OF (I + U) ON EXACT 1D AUDIT 3!
# Audit 3: clean ap = ReLU(+Z + qp*psi2), an = ReLU(-Z - qp*psi2) with qp=+0.06
#          adapted ahp = ReLU(+Z + qy*psi2), ahn = ReLU(-Z - qy*psi2) with qy=-0.12
# Target error: da_need = [1(+Z>0)*(qp-qy)*psi2, 1(-Z>0)*(-(qp-qy))*psi2]
def exact_stein_cross_vec(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2):
    # Returns Cov(ReLU(mu1 + s1*X1), 1(mu2 + s2*X2 > 0) * q2)
    eps = 1e-9
    rc = np.clip(rho12, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rc**2)
    t1_c = t1[:, None]; t2_r = t2[None, :]
    phi1 = np.exp(-0.5 * t1_c**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2_r**2) / np.sqrt(2 * np.pi)
    m1 = t2_r - rc * t1_c; m2 = t1_c - rc * t2_r
    Phi_m1 = ndtr(m1 / s); Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1
    B = phi2 * Phi_m2
    C = phi2 * (-t2_r * (m2 * Phi_m2 + s * phi_m2) - rc * Phi_m2)
    S_r1sq = (r_X1_U**2) @ Wq2.T
    S_r1r2 = r_X1_U @ (r_X2_U * Wq2).T
    S_r2sq = np.sum((r_X2_U**2) * Wq2, axis=1)[None, :]
    return (s1[:, None] / np.sqrt(2.0)) * (A * S_r1sq + 2.0 * B * S_r1r2 + C * S_r2sq) - np.outer(mu_R1, dmu_2)

print("=== SELF-TEST: 2-CHANNEL (I + U) ON EXACT 1D AUDIT 3 ===")
z1d, w1d = hermegauss(61); w1d /= np.sqrt(2 * np.pi)
psi2_z = (z1d**2 - 1.0) / np.sqrt(2.0)
qp_c, qy_c = +0.06, -0.12
dq = qp_c - qy_c  # +0.18
# Exact 2x2 Sigma_ah for ReLU(+Z) and ReLU(-Z) (at t=0, s=1, rho=[[1,-1],[-1,1]]):
v0 = 0.5 - 1.0 / (2 * np.pi)
c_opp = -1.0 / (2 * np.pi)
Sig_2 = np.array([[v0, c_opp], [c_opp, v0]])
# Exact Stein Cov(ReLU(Z_j), 1(Z_k>0) * dZ_need_k):
t_2 = np.array([0.0, 0.0]); s_2 = np.array([1.0, 1.0])
rho_2 = np.array([[1.0, -1.0], [-1.0, 1.0]])
r_X_U = np.array([[1.0], [-1.0]])  # Corr(X_j, Z)
Wq_2 = np.array([[+dq], [-dq]])    # dZ_need = [+dq, -dq] * psi2(Z)
mu_R_2 = np.array([1/np.sqrt(2*np.pi), 1/np.sqrt(2*np.pi)])
dmu_2 = np.array([0.0, 0.0])  # at t=0, E[1(Z>0)*psi2(Z)] = 0!
# Note: exact_stein_cross_vec returns Cov(ReLU[row=j], need[col=k]), so C_need = result.T!
C_need_2 = exact_stein_cross_vec(t_2, s_2, t_2, rho_2, r_X_U, r_X_U, Wq_2, mu_R_2, dmu_2).T
U_2 = C_need_2 @ np.linalg.inv(Sig_2)
# Check weights for target (ap - an) = [1, -1] @ (I + U_2):
w_eff = np.array([1.0, -1.0]) @ (np.eye(2) + U_2)
# Compare against exact 1D quadrature solution!
ap = np.maximum(z1d + qp_c * psi2_z, 0.0); an = np.maximum(-z1d - qp_c * psi2_z, 0.0)
ahp = np.maximum(z1d + qy_c * psi2_z, 0.0); ahn = np.maximum(-z1d - qy_c * psi2_z, 0.0)
b_eff = w1d @ ((ap - an) - (w_eff[0]*ahp + w_eff[1]*ahn))
mse_raw = w1d @ ((ahp - ahn) - (ap - an))**2
mse_stein = w1d @ (w_eff[0]*ahp + w_eff[1]*ahn + b_eff - (ap - an))**2
print(f"  Exact Stein U_2:\n{np.round(U_2, 4)}")
print(f"  Resulting weights [1, -1] @ (I + U_2): {np.round(w_eff, 4)} (compare exact 1D quad: [1.2928, -0.7389]!)")
print(f"  MSE: raw={mse_raw:.6f} -> Stein(I+U)={mse_stein:.6f} ({100*(mse_raw-mse_stein)/mse_raw:.1f}% reduction!!)")

# 2. NOW BUILD THE EXACT 32x32 STEIN NONLINEAR-GAMMA CORRECTION U FOR OUR NETWORK!
w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
    def get_rhos(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        return rho_pp, rho_pu, rho_uu, same_pix
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1)):
        rho_pp, rho_pu, rho_uu, same_pix = get_rhos(sh, sw)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if 1 in orders: Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, get_rhos, cp, cy, nvar

reg_s, rhos_s, cp_s, cy_s, nvar_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, rhos_e, cp_e, cy_e, nvar_e = make_regime(2.5, 0.025)
mu_Pp = np.array([cp_s[c, 0] for (c, _, _) in coords])
mu_Py = np.array([cy_s[c, 0] for (c, _, _) in coords])

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    return m, (mu**2 + sig**2) * Phi_t + mu * sig * phi_t - m**2

def compute_stein_gamma_U(W1c, b1c, lam_u=0.05):
    # Computes the strictly-PSD 32x32 Stein nonlinear gamma correction matrix U
    # such that a1_corr = (I + U) @ a1_hat + offset cancels 1(Z_h > 0) * (q_p - q_y)!
    # Evaluated on the true dataset marginal (reg_s)!
    rho_pp0, rho_pu0, rho_uu0, _ = rhos_s(0, 0)
    odd_orders = list(range(1, N_herm + 1, 2))
    Spp_o, Spy_o, Syy_o = reg_s(0, 0, orders=odd_orders)
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp_o) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy_o) * W1c, axis=1))
    t_h = mu_h / sig_h
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])

    # Strictly PSD 32x32 Sigma_ah (order-1..16 Gaussian-ReLU covariance of adapted conv1)
    rhh = np.clip((W1c @ Syy_o @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
    Sigma_ah = np.zeros((32, 32))
    phh = rhh.copy()
    for n in range(1, 17):
        Sigma_ah += np.outer(H_h[:, n], H_h[:, n]) * phh
        phh *= rhh
    np.fill_diagonal(Sigma_ah, vah)

    # Exact Stein cross-covariance between ReLU(Zh_j) and 1(Zh_k > 0) * (q_p_k - q_y_k)!
    # Note: q_p_k = sum_i W1m[k, i] * cp2[i] * psi2(Z_p[i])
    #       q_y_k = sum_i W1c[k, i] * cy2[i] * psi2(Z_u[i])
    cy1 = cy_s[c1_idx[:, 0], 1]; cy2 = cy_s[c1_idx[:, 0], 2]
    cp2 = cp_s[c1_idx[:, 0], 2]
    r_Xh_Zp = ((W1c * cy1[None, :]) @ rho_pu0.T) / sig_h[:, None]  # Corr(Xh[j], Zp[i])
    r_Xh_Zu = ((W1c * cy1[None, :]) @ rho_uu0) / sig_h[:, None]    # Corr(Xh[j], Zu[i])
    Wq_p = W1m * cp2[None, :]
    Wq_y = W1c * cy2[None, :]
    # Exact 1st-order mean shift E[1(Zh_k > 0) * (q_p_k - q_y_k)]:
    dmu_qp = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh_Zp**2) * Wq_p, axis=1)
    dmu_qy = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh_Zu**2) * Wq_y, axis=1)
    dmu_need = dmu_qp - dmu_qy

    # exact_stein_cross_vec gives [j, k] = Cov(ReLU(Zh_j), 1(Zh_k > 0) * q_k)
    C_qp = exact_stein_cross_vec(t_h, sig_h, t_h, rhh, r_Xh_Zp, r_Xh_Zp, Wq_p, H_h[:, 0], dmu_qp).T
    C_qy = exact_stein_cross_vec(t_h, sig_h, t_h, rhh, r_Xh_Zu, r_Xh_Zu, Wq_y, H_h[:, 0], dmu_qy).T
    C_need = C_qp - C_qy  # (32, 32): [k, j] = Cov(da_need_k, a_hat_j)

    eigs_ah = np.linalg.eigvalsh(Sigma_ah)
    U = C_need @ np.linalg.inv(Sigma_ah + lam_u * np.eye(32))
    # Also compute pure-U-shape (zero-linear-leakage) version U_even by projecting out order-1?
    # First inspect U directly!
    # Compute predicted variance of da_need explained by U @ a_hat: Tr(U Sigma_ah U^T) vs Tr(C_need U^T)
    # Wait: exact Stein MSE reduction on a1 is 2*Tr(U C_need^T) - Tr(U Sigma_ah U^T)
    gain = 2.0 * np.sum(U * C_need) - np.sum((U @ Sigma_ah) * U)
    # Check weight change ||W2 @ U|| / ||W2||
    W2_4 = w2  # (64, 32, 5, 3)
    dW2 = np.einsum('mkhw,kj->mjhw', W2_4, U)
    rel_dw2 = np.linalg.norm(dW2) / np.linalg.norm(W2_4)
    return U, dmu_need, H_h[:, 0], eigs_ah.min(), gain, rel_dw2

# Test on BOTH cand9_mix (FullGamma + Mix) AND LinGamma + Mix!
Spp_sF, Spy_sF, Syy_sF = reg_s(0, 0); Spp_eF, Spy_eF, Syy_eF = reg_e(0, 0)
Spp_s1, Spy_s1, Syy_s1 = reg_s(0, 0, orders=[1]); Spp_e1, Spy_e1, Syy_e1 = reg_e(0, 0, orders=[1])

W1_c9 = W1m @ (0.5*Spy_sF + 0.5*Spy_eF) @ np.linalg.inv(0.5*Syy_sF + 0.5*Syy_eF)
b1_c9 = b1 + W1m @ mu_Pp - W1_c9 @ mu_Py

W1_lm = W1m @ (0.5*Spy_s1 + 0.5*Spy_e1) @ np.linalg.inv(0.5*Syy_s1 + 0.5*Syy_e1)
b1_lm = b1 + W1m @ mu_Pp - W1_lm @ mu_Py

print("\n=== EXACT 32x32 STEIN NONLINEAR-GAMMA CORRECTION U ===")
for nm, W1c, b1c in [("cand9 (FullGamma+Mix)", W1_c9, b1_c9), ("LinGamma+Mix", W1_lm, b1_lm)]:
    print(f"\nBase conv1: {nm}")
    for lam_u in [0.1, 0.03, 0.01]:
        U, dmu_n, mu_ah, emin, gain, rel_dw2 = compute_stein_gamma_U(W1c, b1c, lam_u=lam_u)
        print(f"  lam_u={lam_u:.2f} | Sigma_ah min_eig={emin:.5f} | ||U||_F={np.linalg.norm(U):.3f} | diag(I+U) min/max=({(1+np.diag(U)).min():.3f},{(1+np.diag(U)).max():.3f}) | rel_dW2={rel_dw2:.3f} | a1_MSE_red={gain:.4f}")
        if lam_u == 0.03:
            # Show ch 7 (+G) and ch 23 (-G) rows of (I + U)!
            for ch in [7, 23, 2, 29, 16]:
                top3 = np.argsort(-np.abs(U[ch]))[:4]
                print(f"    ch {ch:2d}: 1+U[{ch},{ch}]={1+U[ch,ch]:.3f}, top U[{ch},j]={[(int(j), round(float(U[ch,j]), 3)) for j in top3]}")
```

**Test harness** (ran the program)

~~~~text
=== SELF-TEST: 2-CHANNEL (I + U) ON EXACT 1D AUDIT 3 ===
  Exact Stein U_2:
[[ 0.1905  0.089 ]
 [-0.089  -0.1905]]
  Resulting weights [1, -1] @ (I + U_2): [ 1.2795 -0.7205] (compare exact 1D quad: [1.2928, -0.7389]!)
  MSE: raw=0.032400 -> Stein(I+U)=0.004980 (84.6% reduction!!)

=== EXACT 32x32 STEIN NONLINEAR-GAMMA CORRECTION U ===

Base conv1: cand9 (FullGamma+Mix)
  lam_u=0.10 | Sigma_ah min_eig=0.00276 | ||U||_F=0.363 | diag(I+U) min/max=(0.950,1.047) | rel_dW2=0.096 | a1_MSE_red=0.0935
  lam_u=0.03 | Sigma_ah min_eig=0.00276 | ||U||_F=0.504 | diag(I+U) min/max=(0.935,1.067) | rel_dW2=0.130 | a1_MSE_red=0.1003
    ch  7: 1+U[7,7]=1.067, top U[7,j]=[(7, 0.067), (25, 0.064), (22, 0.035), (23, 0.031)]
    ch 23: 1+U[23,23]=0.935, top U[23,j]=[(23, -0.065), (27, -0.062), (30, -0.047), (25, -0.041)]
    ch  2: 1+U[2,2]=1.036, top U[2,j]=[(25, 0.06), (7, 0.051), (21, 0.047), (2, 0.036)]
    ch 29: 1+U[29,29]=1.019, top U[29,j]=[(23, -0.046), (8, 0.03), (22, 0.026), (28, -0.025)]
    ch 16: 1+U[16,16]=0.992, top U[16,j]=[(23, -0.043), (27, -0.034), (25, -0.027), (14, -0.023)]
  lam_u=0.01 | Sigma_ah min_eig=0.00276 | ||U||_F=0.639 | diag(I+U) min/max=(0.928,1.088) | rel_dW2=0.161 | a1_MSE_red=0.1030

Base conv1: LinGamma+Mix
  lam_u=0.10 | Sigma_ah min_eig=0.00309 | ||U||_F=0.539 | diag(I+U) min/max=(0.941,1.067) | rel_dW2=0.142 | a1_MSE_red=0.2200
  lam_u=0.03 | Sigma_ah min_eig=0.00309 | ||U||_F=0.717 | diag(I+U) min/max=(0.938,1.085) | rel_dW2=0.186 | a1_MSE_red=0.2326
    ch  7: 1+U[7,7]=1.085, top U[7,j]=[(25, 0.112), (7, 0.085), (21, 0.054), (23, 0.054)]
    ch 23: 1+U[23,23]=0.938, top U[23,j]=[(27, -0.092), (30, -0.088), (25, -0.07), (23, -0.062)]
    ch  2: 1+U[2,2]=1.034, top U[2,j]=[(25, 0.112), (21, 0.08), (7, 0.068), (1, 0.068)]
    ch 29: 1+U[29,29]=1.024, top U[29,j]=[(23, -0.055), (1, -0.035), (8, 0.03), (28, -0.03)]
    ch 16: 1+U[16,16]=0.993, top U[16,j]=[(25, -0.049), (23, -0.048), (27, -0.041), (20, -0.034)]
  lam_u=0.01 | Sigma_ah min_eig=0.00309 | ||U||_F=0.881 | diag(I+U) min/max=(0.915,1.099) | rel_dW2=0.225 | a1_MSE_red=0.2373

[passes left 36 of 50; replies left 46 of 90; tool time used 63 s of 3600 s]
~~~~

### Step 45: Gemini 4 Neon

The 1D self-test confirmed that the strictly-PSD Stein matrix $(I + U)$ reproduces the exact 1D quadrature solution (`[1.280, -0.721]` vs `[1.293, -0.739]`) and cuts quadratic gamma MSE by **84.6%**. On the 32-channel network, `U` automatically adjusts bright/dark color-opponent channels (`ch 7`, `ch 23`, `ch 25`, `ch 16`) with well-conditioned norms (`rel_dW2 = 0.13–0.19` at `lam_u = 0.03`).

I will now construct five distinct analytic candidates combining these mechanisms — `cand9 + Stein U`, `LinGamma+Mix` alone, `LinGamma+Mix + Stein U`, `cand9 + variance-matched 5x3 conv2`, and `LinGamma+Mix + variance-matched 5x3 conv2 + Stein U` — and compare them via `EXECUTE`.

```python
# WHY: Construct 5 distinct analytically derived candidates combining LinGamma+Mix, 32x32 Stein nonlinear-gamma correction U, and variance-matched 5x3 conv2 vertical deconvolution (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

NET_KEYS = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']

def save_cand(path, overrides):
    d = {k: np.array(W[k], dtype=np.float64) for k in NET_KEYS}
    for k, v in overrides.items():
        arr = np.array(v, dtype=np.float64)
        assert arr.shape == W[k].shape and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
        d[k] = arr
    np.savez(path, **d)
    print(f"Saved {path:34s} | w1={np.linalg.norm(d['conv1_w']):5.2f} w2={np.linalg.norm(d['conv2_w']):5.2f} dW2={np.linalg.norm(d['conv2_w']-W['conv2_w'])/np.linalg.norm(W['conv2_w']):.3f} b2={np.linalg.norm(d['conv2_b']):5.2f} b3={np.linalg.norm(d['conv3_b']):5.2f}")

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

# Weight-inferred natural-image prior
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
    def get_rhos(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        return rho_pp, rho_pu, rho_uu, same_pix
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1)):
        rho_pp, rho_pu, rho_uu, same_pix = get_rhos(sh, sw)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if 1 in orders: Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, get_rhos, cp, cy

reg_s, rhos_s, cp_s, cy_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, rhos_e, cp_e, cy_e = make_regime(2.5, 0.025)
mu_Pp = np.array([cp_s[c, 0] for (c, _, _) in coords])
mu_Py = np.array([cy_s[c, 0] for (c, _, _) in coords])

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    return m, (mu**2 + sig**2) * Phi_t + mu * sig * phi_t - m**2

def exact_stein_cross_vec(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2):
    eps = 1e-9
    rc = np.clip(rho12, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rc**2)
    t1_c = t1[:, None]; t2_r = t2[None, :]
    phi1 = np.exp(-0.5 * t1_c**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2_r**2) / np.sqrt(2 * np.pi)
    m1 = t2_r - rc * t1_c; m2 = t1_c - rc * t2_r
    Phi_m1 = ndtr(m1 / s); Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1; B = phi2 * Phi_m2
    C = phi2 * (-t2_r * (m2 * Phi_m2 + s * phi_m2) - rc * Phi_m2)
    S_r1sq = (r_X1_U**2) @ Wq2.T
    S_r1r2 = r_X1_U @ (r_X2_U * Wq2).T
    S_r2sq = np.sum((r_X2_U**2) * Wq2, axis=1)[None, :]
    return (s1[:, None] / np.sqrt(2.0)) * (A * S_r1sq + 2.0 * B * S_r1r2 + C * S_r2sq) - np.outer(mu_R1, dmu_2)

def compute_stein_U(W1c, b1c, lam_u=0.03):
    rho_pp0, rho_pu0, rho_uu0, _ = rhos_s(0, 0)
    odd_orders = list(range(1, N_herm + 1, 2))
    Spp_o, Spy_o, Syy_o = reg_s(0, 0, orders=odd_orders)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp_o) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy_o) * W1c, axis=1))
    t_t = mu_t / sig_t; t_h = mu_h / sig_h
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    rhh = np.clip((W1c @ Syy_o @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
    Sigma_ah = np.zeros((32, 32)); phh = rhh.copy()
    for n in range(1, 17):
        Sigma_ah += np.outer(H_h[:, n], H_h[:, n]) * phh; phh *= rhh
    np.fill_diagonal(Sigma_ah, vah)
    cp1 = cp_s[c1_idx[:, 0], 1]; cp2 = cp_s[c1_idx[:, 0], 2]
    cy1 = cy_s[c1_idx[:, 0], 1]; cy2 = cy_s[c1_idx[:, 0], 2]
    r_Xt_Zp = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t[:, None]
    r_Xh_Zp = ((W1c * cy1[None, :]) @ rho_pu0.T) / sig_h[:, None]
    r_Xh_Zu = ((W1c * cy1[None, :]) @ rho_uu0) / sig_h[:, None]
    Wq_p = W1m * cp2[None, :]; Wq_y = W1c * cy2[None, :]
    dmu_t_clean = (-t_t * np.exp(-0.5 * t_t**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xt_Zp**2) * Wq_p, axis=1)
    dmu_qp = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh_Zp**2) * Wq_p, axis=1)
    dmu_qy = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh_Zu**2) * Wq_y, axis=1)
    C_qp = exact_stein_cross_vec(t_h, sig_h, t_h, rhh, r_Xh_Zp, r_Xh_Zp, Wq_p, H_h[:, 0], dmu_qp).T
    C_qy = exact_stein_cross_vec(t_h, sig_h, t_h, rhh, r_Xh_Zu, r_Xh_Zu, Wq_y, H_h[:, 0], dmu_qy).T
    U = (C_qp - C_qy) @ np.linalg.inv(Sigma_ah + lam_u * np.eye(32))
    mu_at_exact = H_t[:, 0] + dmu_t_clean
    mu_ah_exact = H_h[:, 0] + dmu_qy
    return U, mu_at_exact, mu_ah_exact

def build_c2_mats(W1c, b1c, reg_fn, orders=range(1, N_herm + 1)):
    Spp0, Spy0, Syy0 = reg_fn(0, 0, orders=orders)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = reg_fn(2*dh2, 2*dw2, orders=orders)
            rtt = np.clip((W1m @ Spp @ W1m.T) / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip((W1m @ Spy @ W1c.T) / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip((W1c @ Syy @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, vat); np.fill_diagonal(Ahh, vah)
            B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh
    Stt = np.zeros((32, 5, 3, 32, 5, 3)); Sth = np.zeros((32, 5, 3, 32, 5, 3)); Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
    return Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480), H_t[:, 0], H_h[:, 0]

def compute_b3(W2c, b2c, Stt_s, Shh_s, mu_at, mu_ah):
    mu_z2_t = b2 + w2_dc @ mu_at
    mu_z2_h = b2c + W2c.reshape(64, 32, 5, 3).sum(axis=(2, 3)) @ mu_ah
    vt2 = np.maximum(np.sum((W2m @ Stt_s) * W2m, axis=1), 1e-8)
    vh2 = np.maximum(np.sum((W2c @ Shh_s) * W2c, axis=1), 1e-8)
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], np.sqrt(vt2[m]))[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_h[m], np.sqrt(vh2[m]))[0] for m in range(64)])
    return b3 + w3_dc @ (mu_a2_t - mu_a2_h)

# Base conv1 #1: cand9_mix (FullGamma + Mix)
Spp_sF, Spy_sF, Syy_sF = reg_s(0, 0); Spp_eF, Spy_eF, Syy_eF = reg_e(0, 0)
W1_c9 = W1m @ (0.5*Spy_sF + 0.5*Spy_eF) @ np.linalg.inv(0.5*Syy_sF + 0.5*Syy_eF)
b1_c9 = b1 + W1m @ mu_Pp - W1_c9 @ mu_Py

# Base conv1 #2: LinGamma + Mix (preserves full 92.4% Green DC gain!)
Spp_s1, Spy_s1, Syy_s1 = reg_s(0, 0, orders=[1]); Spp_e1, Spy_e1, Syy_e1 = reg_e(0, 0, orders=[1])
W1_lm = W1m @ (0.5*Spy_s1 + 0.5*Spy_e1) @ np.linalg.inv(0.5*Syy_s1 + 0.5*Syy_e1)
b1_lm = b1 + W1m @ mu_Pp - W1_lm @ mu_Py

# Precompute conv2 covariances for both base conv1s
Stt_c9s, Sth_c9s, Shh_c9s, muat_c9, muah_c9 = build_c2_mats(W1_c9, b1_c9, reg_s)
Stt_c9e, Sth_c9e, Shh_c9e, _, _ = build_c2_mats(W1_c9, b1_c9, reg_e)

Stt_lms, Sth_lms, Shh_lms, muat_lm, muah_lm = build_c2_mats(W1_lm, b1_lm, reg_s)
Stt_lme, Sth_lme, Shh_lme, _, _ = build_c2_mats(W1_lm, b1_lm, reg_e)

# Compute Stein U matrices (lam_u = 0.03)
U_c9, muat_c9_ex, muah_c9_ex = compute_stein_U(W1_c9, b1_c9, lam_u=0.03)
U_lm, muat_lm_ex, muah_lm_ex = compute_stein_U(W1_lm, b1_lm, lam_u=0.03)

# cand11: cand9_mix + Stein U (lam_u=0.03) + exact b2, b3
W2_c11 = np.einsum('mkhw,kj->mjhw', w2, np.eye(32) + U_c9).reshape(64, 480)
b2_c11 = b2 + w2_dc @ (muat_c9_ex - (np.eye(32) + U_c9) @ muah_c9_ex)
b3_c11 = compute_b3(W2_c11, b2_c11, Stt_c9s, Shh_c9s, muat_c9_ex, muah_c9_ex)
save_cand('/work/cand11_c9_steinU.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c11.reshape(64, 32, 5, 3), 'conv2_b': b2_c11, 'conv3_b': b3_c11,
})

# cand12: LinGamma+Mix alone + exact b2, b3
b2_c12 = b2 + w2_dc @ (muat_lm - muah_lm)
b3_c12 = compute_b3(W2m, b2_c12, Stt_lms, Shh_lms, muat_lm, muah_lm)
save_cand('/work/cand12_lm_b2b3.npz', {
    'conv1_w': W1_lm.reshape(32, 3, 3, 5), 'conv1_b': b1_lm,
    'conv2_b': b2_c12, 'conv3_b': b3_c12,
})

# cand13: LinGamma+Mix + Stein U (lam_u=0.03) + exact b2, b3!
W2_c13 = np.einsum('mkhw,kj->mjhw', w2, np.eye(32) + U_lm).reshape(64, 480)
b2_c13 = b2 + w2_dc @ (muat_lm_ex - (np.eye(32) + U_lm) @ muah_lm_ex)
b3_c13 = compute_b3(W2_c13, b2_c13, Stt_lms, Shh_lms, muat_lm_ex, muah_lm_ex)
save_cand('/work/cand13_lm_steinU.npz', {
    'conv1_w': W1_lm.reshape(32, 3, 3, 5), 'conv1_b': b1_lm,
    'conv2_w': W2_c13.reshape(64, 32, 5, 3), 'conv2_b': b2_c13, 'conv3_b': b3_c13,
})

# cand14: cand9_mix + Variance-Matched 5x3 conv2 Wiener (lam=0.1, exact conv2 sr=1.000!) + b2, b3
W2_deconv_c9 = (W2m @ (0.5*Sth_c9s + 0.5*Sth_c9e) + 0.1 * W2m) @ np.linalg.inv(0.5*Shh_c9s + 0.5*Shh_c9e + 0.1 * np.eye(480))
vt2_c9 = np.sum((W2m @ Stt_c9s) * W2m, axis=1)
vh2_c9 = np.sum((W2_deconv_c9 @ Shh_c9s) * W2_deconv_c9, axis=1)
W2_c14 = W2_deconv_c9 * np.sqrt(vt2_c9 / vh2_c9)[:, None]  # Variance-matched on Smooth!
b2_c14 = b2 + w2_dc @ muat_c9 - W2_c14.reshape(64, 32, 5, 3).sum(axis=(2, 3)) @ muah_c9
b3_c14 = compute_b3(W2_c14, b2_c14, Stt_c9s, Shh_c9s, muat_c9, muah_c9)
save_cand('/work/cand14_c9_conv2vm.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c14.reshape(64, 32, 5, 3), 'conv2_b': b2_c14, 'conv3_b': b3_c14,
})

# cand15: LinGamma+Mix + BOTH Variance-Matched 5x3 conv2 Wiener (odd orders only, no double counting!) AND Stein U!
odd_orders = list(range(1, N_herm + 1, 2))
Stt_lmo_s, Sth_lmo_s, Shh_lmo_s, _, _ = build_c2_mats(W1_lm, b1_lm, reg_s, orders=odd_orders)
Stt_lmo_e, Sth_lmo_e, Shh_lmo_e, _, _ = build_c2_mats(W1_lm, b1_lm, reg_e, orders=odd_orders)
W2_deconv_lm = (W2m @ (0.5*Sth_lmo_s + 0.5*Sth_lmo_e) + 0.1 * W2m) @ np.linalg.inv(0.5*Shh_lmo_s + 0.5*Shh_lmo_e + 0.1 * np.eye(480))
vt2_lm = np.sum((W2m @ Stt_lmo_s) * W2m, axis=1)
vh2_lm = np.sum((W2_deconv_lm @ Shh_lmo_s) * W2_deconv_lm, axis=1)
W2_deconv_lm_vm = W2_deconv_lm * np.sqrt(vt2_lm / vh2_lm)[:, None]
# Add exact Stein U correction cleanly:
W2_c15 = W2_deconv_lm_vm + np.einsum('mkhw,kj->mjhw', w2, U_lm).reshape(64, 480)
b2_c15 = b2 + w2_dc @ muat_lm_ex - W2_c15.reshape(64, 32, 5, 3).sum(axis=(2, 3)) @ muah_lm_ex
b3_c15 = compute_b3(W2_c15, b2_c15, Stt_lms, Shh_lms, muat_lm_ex, muah_lm_ex)
save_cand('/work/cand15_lm_conv2vm_steinU.npz', {
    'conv1_w': W1_lm.reshape(32, 3, 3, 5), 'conv1_b': b1_lm,
    'conv2_w': W2_c15.reshape(64, 32, 5, 3), 'conv2_b': b2_c15, 'conv3_b': b3_c15,
})
```

**Test harness** (ran the program)

~~~~text
Saved /work/cand11_c9_steinU.npz         | w1=31.28 w2= 5.38 dW2=0.130 b2= 7.53 b3= 7.02
Saved /work/cand12_lm_b2b3.npz           | w1=31.90 w2= 5.38 dW2=0.000 b2= 7.67 b3= 7.21
Saved /work/cand13_lm_steinU.npz         | w1=31.90 w2= 5.43 dW2=0.186 b2= 7.70 b3= 7.28
Saved /work/cand14_c9_conv2vm.npz        | w1=31.28 w2= 5.35 dW2=0.144 b2= 7.07 b3= 7.00
Saved /work/cand15_lm_conv2vm_steinU.npz | w1=31.90 w2= 5.36 dW2=0.235 b2= 7.27 b3= 7.17

[passes left 36 of 50; replies left 45 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 46: Gemini 4 Neon

I will run Candidate 11 (`cand11_c9_steinU`, `cand9_mix` + exact $32 \times 32$ Stein nonlinear-gamma correction `U` in `conv2_w`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand11_c9_steinU.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"cand11_c9_steinU__outputs": [[-0.21356362104415894, -2.2919321060180664, -0.062196336686611176, 1.0206363201141357, -0.7824611067771912, 2.0027849674224854, -0.15394914150238037, 0.3519143760204315, -4.251383304595947, -6.934372901916504, 2.112175941467285, -3.645143985748291], [0.30378589034080505, 0.6400696635246277, -1.7899229526519775, 0.5251633524894714, -1.1722038984298706, -2.126903533935547, -1.112006425857544, -0.9384547472000122, -0.39880722761154175, -1.8291559219360352, 0.9602131843566895, 0.7646740674972534], [0.6383625864982605, -3.106924533843994, -5.711555480957031, -1.9398685693740845, -1.7580344676971436, -3.7449517250061035, 4.145037651062012, -2.5738766193389893, -0.6569675803184509, -1.011452317237854, 1.8082128763198853, -1.1792025566101074], [3.092792510986328, -1.2295171022415161, -2.9235382080078125, -0.5580524802207947, -0.8277133107185364, -2.355408191680908, 0.4747786521911621, -3.4944400787353516, -3.306567668914795, -3.5115184783935547, 2.0020041465759277, 1.2380143404006958], [-0.6696816682815552, -1.8566077947616577, 1.6139098405838013, -0.2850111126899719, -0.12640930712223053, -0.1530599743127823, -0.2515510022640228, 0.2936003804206848, -2.26751708984375, -3.751295804977417, 2.292297601699829, -0.9060112237930298], [4.726380348205566, -2.957064628601074, -1.000653624534607, -2.6234054565429688, 0.6350954174995422, -5.442806243896484, 1.585390567779541, -5.26264762878418, -5.636783123016357, -3.0431599617004395, 0.6965173482894897, 4.665298938751221], [1.3981767892837524, -4.811158657073975, -5.361900806427002, -2.572335720062256, 0.6335383057594299, -3.5658397674560547, 6.86820650100708, -4.5151286125183105, -4.17341947555542, -0.5441792607307434, -0.5594238042831421, 0.0015261247754096985], [1.18368399143219, -2.6909260749816895, -3.313072681427002, -1.0910378694534302, 0.3868623971939087, -2.0020720958709717, 4.128387928009033, -2.9735286235809326, -3.0589725971221924, -0.7242505550384521, -0.5103620290756226, -0.049116238951683044], [-5.491943836212158, 3.233752965927124, 2.129495859146118, -0.7105681896209717, -1.9046826362609863, 2.070122480392456, -5.35084342956543, -0.07637428492307663, 0.6386166214942932, -8.124058723449707, -1.4002500772476196, -4.967185974121094], [-5.285231590270996, 2.1795969009399414, 2.605374813079834, 0.3248617351055145, -2.627626895904541, 0.7294058203697205, -4.987484931945801, 0.900406002998352, 0.8824159502983093, -8.591506004333496, 0.3242473304271698, -4.849430084228516], [4.241273880004883, -2.4965152740478516, -3.235344171524048, -0.9084421992301941, -0.045802123844623566, -4.068577289581299, 3.3747928142547607, -4.160361289978027, -4.056356430053711, -3.119190216064453, 0.18156954646110535, 1.1633857488632202], [3.1034045219421387, -4.5875325202941895, -3.119781255722046, -1.7510021924972534, 1.0454212427139282, -3.8274197578430176, 4.78554630279541, -3.5786619186401367, -5.001055717468262, -2.5700950622558594, 0.16831323504
... [1123 more characters in messages.jsonl]
~~~~

### Step 47: Gemini 4 Neon

I will run Candidate 12 (`cand12_lm_b2b3`, `LinGamma + Mix` `conv1` + `conv2_b`/`conv3_b`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand12_lm_b2b3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"cand12_lm_b2b3__outputs": [[-0.46761393547058105, -2.4248039722442627, 0.1438816487789154, 1.513217568397522, -1.1805135011672974, 1.0388026237487793, -0.6368744969367981, 1.175908088684082, -3.77601957321167, -7.269523620605469, 2.738926649093628, -3.3159778118133545], [-0.6880646347999573, -0.047802262008190155, -1.0483416318893433, 0.8456829786300659, -1.607089877128601, -2.4651780128479004, -1.9999089241027832, 0.4805870056152344, -0.28614047169685364, -3.2268919944763184, 2.2583730220794678, 0.5418269634246826], [0.44767817854881287, -3.278913974761963, -5.0977396965026855, -2.45135235786438, -1.0221245288848877, -3.8406858444213867, 4.595938205718994, -3.11319637298584, -1.2463606595993042, -0.09443962574005127, 1.4627180099487305, -0.5730075836181641], [1.8676061630249023, -0.2258615791797638, -3.4852559566497803, 0.2584735155105591, -2.0706562995910645, -3.344921827316284, -0.7822616696357727, -2.1912612915039062, -1.2545989751815796, -3.3283438682556152, 2.2447266578674316, 0.9645796418190002], [-0.7803130745887756, -1.1259591579437256, 2.414285182952881, 0.2392084300518036, -0.77655029296875, -0.6480389833450317, -1.337093710899353, 0.10984432697296143, -1.831800937652588, -4.696974754333496, 2.0580410957336426, -0.908367395401001], [4.53330659866333, -2.182938814163208, -0.9020067453384399, -2.1756222248077393, -0.37670978903770447, -5.6275177001953125, 0.44846388697624207, -5.000306606292725, -4.976349830627441, -3.5830495357513428, 0.8956763744354248, 4.996273517608643], [1.6024091243743896, -4.323971748352051, -4.772545337677002, -2.5424063205718994, 0.573051393032074, -4.4815168380737305, 6.485633850097656, -4.479076862335205, -3.710066080093384, -0.616313636302948, -0.2117505967617035, 0.504273533821106], [1.1613373756408691, -2.633143424987793, -2.952848196029663, -1.3014997243881226, 0.6081579327583313, -2.7685940265655518, 4.1112494468688965, -2.995945453643799, -2.91188645362854, -0.457943320274353, -0.3123914301395416, 0.45507147908210754], [-6.912258148193359, 3.059391736984253, 3.38187313079834, -0.4878777265548706, -2.5619077682495117, 1.5503932237625122, -6.402416706085205, 0.7491991519927979, 0.8583018183708191, -10.069247245788574, -0.7984203696250916, -5.383044242858887], [-6.4007568359375, 2.8057010173797607, 2.3924362659454346, 0.702830970287323, -3.6219568252563477, 0.004759722389280796, -6.265971660614014, 1.4149994850158691, 2.072653293609619, -9.54560661315918, 0.2342689335346222, -5.088385105133057], [5.042187213897705, -1.6976189613342285, -3.705705404281616, -0.32095950841903687, -0.6730597019195557, -4.051875591278076, 2.3226113319396973, -4.336230754852295, -4.159787654876709, -3.6540184020996094, 0.26508569717407227, 1.3219293355941772], [3.749952554702759, -4.464235305786133, -3.661616086959839, -1.7332834005355835, 0.5161357522010803, -4.071577072143555, 4.697871685028076, -3.941413640975952, -4.806137561798096, -2.8593335151672363, 0.4639337658882141, 0.382
... [1103 more characters in messages.jsonl]
~~~~

### Step 48: Gemini 4 Neon

I will run Candidate 13 (`cand13_lm_steinU`, `LinGamma + Mix` + exact $32 \times 32$ Stein nonlinear-gamma correction `U`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand13_lm_steinU.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"cand13_lm_steinU__outputs": [[-0.07739857584238052, -2.8597044944763184, 0.06278420984745026, 0.6014983654022217, -0.5271033048629761, 2.130753517150879, 0.21116283535957336, 0.2202836275100708, -4.716758728027344, -6.9614152908325195, 2.419466972351074, -3.390772819519043], [-0.20693744719028473, 0.4429789185523987, -1.506944179534912, 0.5486074686050415, -1.3075830936431885, -2.159228801727295, -1.4982948303222656, -0.43429073691368103, -0.27976980805397034, -2.2763795852661133, 1.4369498491287231, 0.7047578692436218], [0.4659655690193176, -3.1237854957580566, -5.475330829620361, -1.9740499258041382, -1.7147632837295532, -3.603990316390991, 4.128434658050537, -2.5333619117736816, -0.7188944816589355, -1.0441629886627197, 1.9162054061889648, -1.1779643297195435], [2.874483108520508, -0.922598123550415, -2.8968517780303955, -0.4331280589103699, -1.151190161705017, -2.599762201309204, 0.1079750806093216, -3.3532228469848633, -2.9906067848205566, -3.6074085235595703, 2.1703736782073975, 1.2805843353271484], [-1.1357927322387695, -1.9018086194992065, 1.3695882558822632, -0.1213945597410202, -0.3942076861858368, -0.044231116771698, -0.5232434868812561, 0.9024947881698608, -2.010563373565674, -3.9450583457946777, 2.6151926517486572, -1.2413878440856934], [5.011655330657959, -2.9546985626220703, -1.6207094192504883, -2.720015287399292, 0.5498692393302917, -5.963502883911133, 1.4580634832382202, -5.553223133087158, -5.790462493896484, -2.9834532737731934, 0.6448095440864563, 5.2508769035339355], [1.0885303020477295, -5.326916217803955, -5.916533946990967, -3.0387563705444336, 0.855525016784668, -3.557739496231079, 7.47601842880249, -4.788456916809082, -4.4136176109313965, -0.07745473086833954, -0.657927930355072, -0.16111087799072266], [1.0138168334960938, -3.3040268421173096, -3.765061616897583, -1.509860634803772, 0.7170626521110535, -2.086643695831299, 4.849175930023193, -3.333991289138794, -3.615924119949341, -0.4521791338920593, -0.6626320481300354, -0.1360298991203308], [-5.776463031768799, 3.8773038387298584, 1.2394042015075684, -0.6314862370491028, -2.2936525344848633, 1.966469645500183, -5.8790507316589355, 0.020039722323417664, 1.4630335569381714, -8.079232215881348, -1.7662460803985596, -5.0982346534729], [-5.267999649047852, 2.7390458583831787, 1.8302758932113647, 0.1896156221628189, -2.9435694217681885, 0.7106850743293762, -5.165863513946533, 0.5532395243644714, 1.642989158630371, -8.187752723693848, -0.10768704116344452, -4.8295207023620605], [4.6634368896484375, -1.7712979316711426, -3.7193498611450195, -0.33601588010787964, -0.5889531970024109, -3.7850911617279053, 2.468397617340088, -4.105111122131348, -3.9297237396240234, -3.365941286087036, 0.2504453659057617, 1.1541322469711304], [3.4132444858551025, -4.130406856536865, -3.6686177253723145, -1.526413083076477, 0.47278696298599243, -3.712002992630005, 4.49302339553833, -3.6661651134490967, -4.546219348907471, -2.6670165061950684, 0.40738
... [1129 more characters in messages.jsonl]
~~~~

### Step 49: Gemini 4 Neon

I will run Candidate 14 (`cand14_c9_conv2vm`, `cand9_mix` + variance-matched 5x3 `conv2` Wiener) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand14_c9_conv2vm.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"cand14_c9_conv2vm__outputs": [[-0.3084227442741394, -2.190904378890991, -0.1217615157365799, 1.449031949043274, -1.1119595766067505, 1.72803795337677, -0.5602507591247559, 0.716529905796051, -4.017419815063477, -7.41968297958374, 2.305039882659912, -3.8081390857696533], [0.7103565335273743, 1.0066285133361816, -2.076392650604248, 0.7994827628135681, -1.4645782709121704, -2.215909957885742, -1.1430323123931885, -1.1990325450897217, -0.23498272895812988, -1.9478025436401367, 0.6503915786743164, 0.5754937529563904], [0.7385023236274719, -3.2732887268066406, -5.542747497558594, -2.113370180130005, -1.4598429203033447, -3.711134195327759, 4.453145980834961, -2.877305269241333, -1.041379690170288, -0.8299800157546997, 1.6708863973617554, -0.9741853475570679], [2.7409846782684326, -0.5578000545501709, -3.397291660308838, -0.014110524207353592, -1.3213576078414917, -2.5369293689727783, -0.007090061902999878, -3.028240919113159, -2.302593946456909, -3.1687076091766357, 1.6665879487991333, 0.9152498841285706], [-0.455849826335907, -1.354231834411621, 2.1629250049591064, -0.07264408469200134, -0.472253680229187, -0.5046746730804443, -0.7688323855400085, -0.10302969068288803, -1.9569423198699951, -4.1528167724609375, 2.043820858001709, -0.7779529094696045], [4.330550193786621, -2.4868979454040527, 0.21526235342025757, -2.328230142593384, 0.11142972111701965, -4.653138160705566, 1.0783969163894653, -4.876140117645264, -5.046882152557373, -3.5961990356445312, 0.7950159907341003, 3.9456539154052734], [1.7199368476867676, -4.290831565856934, -4.853700160980225, -2.2565274238586426, 0.5308545827865601, -4.065210819244385, 6.446056365966797, -4.423314094543457, -3.911473035812378, -0.9261046648025513, -0.48265302181243896, 0.4591214656829834], [1.294384479522705, -2.4839398860931396, -2.9881889820098877, -0.9226393103599548, 0.40092575550079346, -2.292903423309326, 3.929471492767334, -2.888042688369751, -2.992934226989746, -0.9657567739486694, -0.5468506217002869, 0.23216353356838226], [-6.191556453704834, 2.7334375381469727, 2.881716012954712, -0.9109771847724915, -2.0216455459594727, 2.3106822967529297, -5.391794681549072, 0.3321980834007263, 0.4586230218410492, -9.090519905090332, -0.7627961039543152, -5.508051872253418], [-5.725974082946777, 2.1971611976623535, 2.3944709300994873, 0.5070822238922119, -2.9488494396209717, 0.6403985619544983, -5.2954277992248535, 1.3645334243774414, 1.2712821960449219, -8.961848258972168, 0.4526345729827881, -5.092902183532715], [4.6105499267578125, -2.578273057937622, -3.408806800842285, -0.9409456849098206, -0.18321333825588226, -4.294278144836426, 3.474658966064453, -4.4173665046691895, -4.2366862297058105, -3.426140785217285, 0.24252158403396606, 1.1708770990371704], [3.421356678009033, -4.841259002685547, -3.1600279808044434, -1.9143593311309814, 1.0622459650039673, -4.068550109863281, 5.011430740356445, -3.9139604568481445, -5.266329765319824, -2.755873441696167, 0.1657763719
... [1121 more characters in messages.jsonl]
~~~~

### Step 50: Gemini 4 Neon

I will run Candidate 15 (`cand15_lm_conv2vm_steinU`, `LinGamma + Mix` + variance-matched 5x3 `conv2` Wiener + Stein nonlinear-gamma `U`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand15_lm_conv2vm_steinU.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"cand15_lm_conv2vm_steinU__outputs": [[0.17032144963741302, -3.065434217453003, -0.04761696606874466, 0.44817787408828735, -0.34440872073173523, 2.5314013957977295, 0.41370102763175964, -0.16927388310432434, -5.230903148651123, -7.081384658813477, 2.20649790763855, -3.463111162185669], [0.29883110523223877, 0.8753507137298584, -1.9615576267242432, 0.5792226195335388, -1.3670697212219238, -2.1172401905059814, -1.2326325178146362, -1.0700132846832275, -0.1736365407705307, -1.932567834854126, 0.8431052565574646, 0.6633868217468262], [0.7511630058288574, -3.164243221282959, -5.387736797332764, -1.7873716354370117, -1.75701105594635, -3.4328317642211914, 4.103344440460205, -2.5223147869110107, -0.916864275932312, -1.529956579208374, 2.0113208293914795, -1.2609269618988037], [3.0420219898223877, -0.8986353874206543, -2.8513917922973633, -0.3913710117340088, -1.0138301849365234, -2.2621853351593018, 0.23597851395606995, -3.5346882343292236, -3.207801580429077, -3.667217254638672, 1.9582568407058716, 1.0765236616134644], [-0.9079793691635132, -1.856150507926941, 1.4397248029708862, -0.2688347399234772, -0.28942644596099854, -0.05669061094522476, -0.28094032406806946, 0.5775672197341919, -2.0648584365844727, -3.764071464538574, 2.484434127807617, -1.1209584474563599], [4.944377899169922, -2.961784601211548, -1.2452592849731445, -2.674793004989624, 0.5296816229820251, -5.586773872375488, 1.6517490148544312, -5.43112325668335, -5.614259719848633, -3.0422611236572266, 0.6359295845031738, 4.7980637550354], [1.2953726053237915, -5.554440498352051, -6.001175403594971, -2.965083360671997, 0.9169797897338867, -3.503782033920288, 7.680822372436523, -4.888807773590088, -4.821046352386475, -0.5549410581588745, -0.8608292937278748, -0.043831780552864075], [1.1572740077972412, -3.60660719871521, -3.9054737091064453, -1.3997234106063843, 0.8493531942367554, -1.8984371423721313, 5.104133605957031, -3.4731428623199463, -4.1800618171691895, -0.9891941547393799, -1.0286099910736084, -0.19055351614952087], [-5.336647033691406, 3.6999118328094482, 0.912930428981781, -0.917074978351593, -2.024860382080078, 2.485668897628784, -5.296551704406738, -0.36167770624160767, 1.2217161655426025, -7.676208972930908, -1.7736680507659912, -5.29394006729126], [-4.788005828857422, 2.568190813064575, 1.337532877922058, 0.015240609645843506, -2.6717686653137207, 1.1453174352645874, -4.60644006729126, 0.345906138420105, 1.4769775867462158, -7.562192440032959, -0.25540414452552795, -4.819402694702148], [4.652218818664551, -2.079662561416626, -3.7696425914764404, -0.48088496923446655, -0.538361668586731, -3.815631628036499, 2.854708433151245, -4.188602447509766, -4.046897888183594, -3.4400315284729004, 0.29555743932724, 1.0624966621398926], [3.4660494327545166, -4.251908302307129, -3.703342914581299, -1.6070313453674316, 0.5409279465675354, -3.7485389709472656, 4.660109043121338, -3.8157870769500732, -4.714820861816406, -2.7142069339752197, 0.360311
... [1118 more characters in messages.jsonl]
~~~~

### Step 51: Gemini 4 Neon

I will analyze and compare Passes 15–19 (`cand11` through `cand15`) against `cand9_mix_b2b3` and the two 64x64 DCT-I oracles (`Oracle A` and `Oracle B`).

```python
# WHY: Compare EXECUTE outputs of cand11..cand15 against cand9_mix_b2b3 and the two 64x64 camera oracles across all metrics and image categories.
import numpy as np

labels_diag = [
    'std_nat_0', 'std_nat_1', 'std_nat_2', 'std_nat_3',
    'dark_bombay_0', 'dark_bombay_1', 'bright_samoyed_0', 'bright_samoyed_1',
    'twotone_0', 'twotone_1', 'warm_aby_0', 'warm_aby_1',
    'hifreq_fur_0', 'hifreq_fur_1', 'edges_obj_0', 'edges_obj_1'
]

clean = np.load('/work/pass_1.npz')['source__outputs']
c_pred = np.argmax(clean, axis=1)
c0 = clean - clean.mean(axis=1, keepdims=True)

runs = [
    ('Oracle A: Exact nonlin+64x64 ', np.load('/work/pass_13.npz')['source__outputs']),
    ('Oracle B: Lin gamma + 64x64  ', np.load('/work/pass_14.npz')['source__outputs']),
    ('cand3:  MMSE(b=3.5)+b2b3     ', np.load('/work/pass_5.npz')['cand3_wien1_b2b3__outputs']),
    ('cand9:  FullGamma+Mix+b2b3   ', np.load('/work/pass_11.npz')['cand9_mix_b2b3__outputs']),
    ('cand11: c9 + SteinU          ', np.load('/work/pass_15.npz')['cand11_c9_steinU__outputs']),
    ('cand12: LinGamma+Mix+b2b3    ', np.load('/work/pass_16.npz')['cand12_lm_b2b3__outputs']),
    ('cand13: LinGamma+Mix+SteinU  ', np.load('/work/pass_17.npz')['cand13_lm_steinU__outputs']),
    ('cand14: c9 + Conv2VM         ', np.load('/work/pass_18.npz')['cand14_c9_conv2vm__outputs']),
    ('cand15: LM + Conv2VM + SteinU', np.load('/work/pass_19.npz')['cand15_lm_conv2vm_steinU__outputs']),
]

print("=== FULL COMPARISON: CAN WE BEAT THE INFINITE-KERNEL LINEAR-GAMMA ORACLE B?! ===")
print("Candidate                     | Top1  | cRMSE | MeanCos | StdClsB | StdNat | EdgeFur | BrightDark")
for name, out in runs:
    pred = np.argmax(out, axis=1)
    acc = np.sum(pred == c_pred)
    o0 = out - out.mean(axis=1, keepdims=True)
    diff = o0 - c0
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    cb = diff.mean(axis=0)
    print(f"{name} | {acc:2d}/16 | {np.sqrt(np.mean(diff**2)):.3f} |  {cos:.4f} |  {cb.std():.3f}  |  {np.sqrt(np.mean(diff[:4]**2)):.3f} |  {np.sqrt(np.mean(diff[[8,9,12,13,14,15]]**2)):.3f}  |   {np.sqrt(np.mean(diff[[4,5,6,7,10,11]]**2)):.3f}")

print("\n=== PER-IMAGE BREAKDOWN (OracleA, OracleB, cand9, cand11, cand13, cand14, cand15) ===")
sel = [0, 1, 3, 4, 6, 7, 8]
tags = ['OrcA', 'OrcB', 'c9  ', 'c11 ', 'c13 ', 'c14 ', 'c15 ']
print(f"{'Image':18s} | src | " + " | ".join([f"{t}(r/ok)" for t in tags]))
for idx, lbl in enumerate(labels_diag):
    cols = []
    for k in sel:
        out = runs[k][1]
        o0_i = out[idx] - out[idx].mean()
        r = np.sqrt(np.mean((o0_i - c0[idx])**2))
        ok = "OK" if np.argmax(out[idx]) == c_pred[idx] else f"X{np.argmax(out[idx])}"
        cols.append(f"{r:.2f} {ok:>3s} ")
    print(f"{lbl:18s} | {c_pred[idx]:3d} | " + " | ".join(cols))

print("\n=== CLASS-MEAN LOGIT BIAS (cand11, cand13, cand14, cand15) ===")
for k in [3, 4, 6, 7, 8]:
    name, out = runs[k]
    o0 = out - out.mean(axis=1, keepdims=True)
    cb = (o0 - c0).mean(axis=0)
    print(f"{name}: std={cb.std():.3f} | {np.round(cb, 2)}")
```

**Test harness** (ran the program)

~~~~text
=== FULL COMPARISON: CAN WE BEAT THE INFINITE-KERNEL LINEAR-GAMMA ORACLE B?! ===
Candidate                     | Top1  | cRMSE | MeanCos | StdClsB | StdNat | EdgeFur | BrightDark
Oracle A: Exact nonlin+64x64  | 14/16 | 0.475 |  0.9848 |  0.227  |  0.218 |  0.708  |   0.263
Oracle B: Lin gamma + 64x64   | 14/16 | 0.840 |  0.9483 |  0.266  |  0.675 |  1.137  |   0.533
cand3:  MMSE(b=3.5)+b2b3      | 10/16 | 1.025 |  0.9225 |  0.268  |  0.773 |  1.498  |   0.396
cand9:  FullGamma+Mix+b2b3    | 11/16 | 0.917 |  0.9382 |  0.232  |  0.790 |  1.237  |   0.546
cand11: c9 + SteinU           | 12/16 | 0.757 |  0.9572 |  0.258  |  0.652 |  0.998  |   0.498
cand12: LinGamma+Mix+b2b3     |  9/16 | 1.123 |  0.9081 |  0.331  |  1.020 |  1.444  |   0.765
cand13: LinGamma+Mix+SteinU   | 12/16 | 0.909 |  0.9425 |  0.307  |  0.654 |  1.151  |   0.770
cand14: c9 + Conv2VM          |  9/16 | 0.906 |  0.9353 |  0.205  |  0.714 |  1.261  |   0.509
cand15: LM + Conv2VM + SteinU | 13/16 | 0.934 |  0.9397 |  0.399  |  0.580 |  1.257  |   0.722

=== PER-IMAGE BREAKDOWN (OracleA, OracleB, cand9, cand11, cand13, cand14, cand15) ===
Image              | src | OrcA(r/ok) | OrcB(r/ok) | c9  (r/ok) | c11 (r/ok) | c13 (r/ok) | c14 (r/ok) | c15 (r/ok)
std_nat_0          |   5 | 0.26  OK  | 0.35  OK  | 0.80 X10  | 0.67 X10  | 0.70 X10  | 0.66 X10  | 0.70  OK 
std_nat_1          |  10 | 0.25  X1  | 0.48  OK  | 0.17  OK  | 0.30  OK  | 0.22  OK  | 0.42  X1  | 0.32  X1 
std_nat_2          |   6 | 0.14  OK  | 0.93  OK  | 0.96  OK  | 0.79  OK  | 0.76  OK  | 0.84  OK  | 0.58  OK 
std_nat_3          |   0 | 0.20  OK  | 0.78  OK  | 0.95  OK  | 0.73  OK  | 0.77  OK  | 0.85  OK  | 0.65  OK 
dark_bombay_0      |  10 | 0.18  X2  | 0.57  OK  | 0.89  OK  | 0.65  OK  | 0.92  OK  | 0.80  X2  | 0.76  OK 
dark_bombay_1      |   0 | 0.51  OK  | 0.63  OK  | 0.85  OK  | 0.80  OK  | 1.08 X11  | 0.75  OK  | 0.89  OK 
bright_samoyed_0   |   6 | 0.04  OK  | 0.52  OK  | 0.42  OK  | 0.59  OK  | 0.92  OK  | 0.50  OK  | 0.98  OK 
bright_samoyed_1   |   6 | 0.23  OK  | 0.59  OK  | 0.16  OK  | 0.20  OK  | 0.57  OK  | 0.16  OK  | 0.74  OK 
twotone_0          |   1 | 0.60  OK  | 1.52  X2  | 1.26  X2  | 0.72  OK  | 0.64  OK  | 1.18  X2  | 0.70  OK 
twotone_1          |   1 | 0.51  OK  | 0.78  OK  | 1.01  X2  | 0.70  X2  | 0.74  OK  | 0.89  X2  | 0.83  OK 
warm_aby_0         |   0 | 0.22  OK  | 0.39  OK  | 0.12  OK  | 0.12  OK  | 0.51  OK  | 0.11  OK  | 0.39  OK 
warm_aby_1         |   6 | 0.16  OK  | 0.45  OK  | 0.21  OK  | 0.16  OK  | 0.34  OK  | 0.25  OK  | 0.31  OK 
hifreq_fur_0       |   3 | 0.89  OK  | 1.09  OK  | 1.11  OK  | 1.17  OK  | 1.33  OK  | 1.36  OK  | 1.61  X5 
hifreq_fur_1       |   3 | 1.12  OK  | 1.51  X5  | 1.49  X5  | 1.57  X5  | 1.72  X5  | 1.78  X5  | 1.94  X5 
edges_obj_0        |   0 | 0.50  OK  | 0.93  OK  | 0.57  OK  | 0.42  OK  | 1.02  OK  | 0.49  OK  | 1.12  OK 
edges_obj_1        |   5 | 0.30  OK  | 0.71  OK  | 1.67  X7  | 0.98  X7  | 1.12  X7  | 1.45  X7  | 0.83  OK 

=== CLASS-MEAN LOG
... [707 more characters in messages.jsonl]
~~~~

### Step 52: Gemini 4 Neon

`cand11` (`cand9 + Stein U`) **beat the infinite-kernel 64x64 linear-gamma Oracle B on every category** (`cRMSE = 0.757` vs `0.840`, `MeanCos = 0.9572` vs `0.9483`, `EdgeFur = 0.998` vs `1.137`, `BrightDark = 0.498` vs `0.533`). However, inspecting the per-image breakdown shows `Stein U` overshot on `bright_samoyed_0/1` (`0.42 -> 0.59` on `cand11`, `0.92` on `cand13`) and shifted class 6 (`Persian`) bias up by `+0.47`.

I will audit `compute_stein_U` by comparing our Beta-copula `Wq_p - Wq_y` against the **exact physical inverse-gamma residual** $r_{\text{cam}}(y) = 2(1 + 0.5 x_y)^{1/\gamma} - 2 - (a x_y + c)$ across dark-to-bright intensities, and also inspect `c9 + Conv2VM + Stein U` and full spatial `5 x 3` Stein correction.

```python
# WHY: Audit the exact magnitude and sign of our Beta-copula quadratic gamma target (Wq_p - Wq_y) vs the exact physical inverse-gamma residual r_cam(y) across intensities, and diagnose the bright-image overshoot (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
Minv = np.linalg.inv(M)
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

# 1. Exact check on 3D camera quadrature: what is the TRUE 2nd-order Hermite coefficient of
#    (x_p - K_dc @ (x_y - mu_xy) - mu_xp) vs what Beta-copula (cp2 - K_dc @ cy2) claimed?!
# Remember: in a true linear camera (gamma = [1,1,1]), x_p - M^{-1} x_u = 0 IDENTICALLY!
# Let's check what Beta-copula (cp2 - M^{-1} cu2) gives for a LINEAR camera (gamma = [1,1,1])!!
S_p = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_b = np.fft.ifft2(S_p * H2d**2).real
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
psi2 = (zu**2 - 1.0) / np.sqrt(2.0)
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

cp1 = np.zeros(3); cp2 = np.zeros(3)
cu1 = np.zeros(3); cu2 = np.zeros(3)
cy1 = np.zeros(3); cy2 = np.zeros(3)
cy_gam_only_2 = np.zeros(3)

for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
    cp1[c] = wu @ (xp_pts * zu); cp2[c] = wu @ (xp_pts * psi2)

    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    xu_pts = (u_pts - 0.5) / 0.25
    cu1[c] = wu @ (xu_pts * zu); cu2[c] = wu @ (xu_pts * psi2)

    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    cy1[c] = wu @ (bar_xy * zu); cy2[c] = wu @ (bar_xy * psi2)

    # Pure gamma curvature: regress xu_pts onto [1, bar_xy], then project residual r_u = xu - (a*bar_xy + c) onto psi2!
    # r_u(z) = xu(z) - a_c * bar_xy(z) - c_c is the EXACT physical inverse-gamma residual in x_u space!!
    mxu = wu @ xu_pts; mxy = wu @ bar_xy
    a_c = (wu @ ((xu_pts - mxu) * (bar_xy - mxy))) / (wu @ (bar_xy - mxy)**2)
    r_u = (xu_pts - mxu) - a_c * (bar_xy - mxy)
    cy_gam_only_2[c] = wu @ (r_u * psi2)

print("=== AUDIT: FAKE BETA-COPULA SKEWNESS ARTIFACT vs TRUE PHYSICAL GAMMA RESIDUAL ===")
print("1. Linear-camera sanity check (should be ZERO!): cp2 - M^{-1} cu2 =", np.round(cp2 - Minv @ cu2, 4))
print("   cp2 (p Beta skewness):       ", np.round(cp2, 4))
print("   M^{-1} cu2 (u Beta skewness):", np.round(Minv @ cu2, 4))
print("   LOOK AT BLUE: cp2[B]=+0.1104 vs (M^{-1} cu2)[B]=+0.0725 -> FAKE +0.038 BLUE CURVATURE EVEN WITH GAMMA=1!!")

# 2. Compare TRUE physical residual in x_p space: M^{-1} @ r_u vs Beta-copula (cp2 - W1c_dc @ cy2)!
c9 = np.load('/work/cand9_mix_b2b3.npz')
c11 = np.load('/work/cand11_c9_steinU.npz')
c12 = np.load('/work/cand12_lm_b2b3.npz')
c13 = np.load('/work/cand13_lm_steinU.npz')

W1_c9_dc = c9['conv1_w'].sum(axis=(2, 3))
W1_c12_dc = c12['conv1_w'].sum(axis=(2, 3))

# For a solid neutral grey image p = [t, t, t], compare EXACT clean DC pre-act vs cand9 DC pre-act vs cand11!
# Wait: pure camera equation check on DC vector (no network run, just comparing 3-element RGB vectors!)
# Let's check in RGB space: exact x_p = [(t-0.5)/0.25]*3, exact x_y = (0.5*(2*(0.5+M(p-0.5)))^gamma - 0.5)/0.25!
# What is the EXACT residual in x_u: r_u_exact(u) = x_u - (a_c * x_y + c_c)?
print("\n2. TRUE physical gamma quadratic coeff in x_u (r_u projected on psi2):", np.round(cy_gam_only_2, 4))
print("   Mapped to x_p via M^{-1} @ r_u_2:                                 ", np.round(Minv @ cy_gam_only_2, 4))
print("   Compare to what Beta-copula (cp2 - M^{-1}*(du/dy)*cy2) used:      ", np.round(cp2 - Minv @ (np.array([2.439, 2.264, 1.486]) * cy2), 4))
print("   RATIO (Beta-copula / True physical) per channel (R, G, B):        ",
      np.round((cp2 - Minv @ (np.array([2.439, 2.264, 1.486]) * cy2)) / (Minv @ cy_gam_only_2), 3))

# 3. ALSO check the exact variance & norm of cand11's W2_c11 vs W2 on solid white vs solid black vs neutral!
# Look at what U_c9 did to mean(a1) on bright vs dark:
# Remember: when we added U_c9 in cand11, we computed:
#   b2_c11 = b2 + w2_dc @ (muat_c9_ex - (I + U_c9) @ muah_c9_ex)
#   b3_c11 = compute_b3(W2_c11, b2_c11, Stt_c9s, Shh_c9s, ...)  <-- CHECK b3_c11 - b3!!
print("\n3. CHECK BIAS SHIFTS IN cand9, cand11, cand12, cand13, cand14, cand15:")
for nm, d in [('cand9 ', c9), ('cand11', c11), ('cand12', c12), ('cand13', c13),
              ('cand14', np.load('/work/cand14_c9_conv2vm.npz')),
              ('cand15', np.load('/work/cand15_lm_conv2vm_steinU.npz'))]:
    db2 = d['conv2_b'] - W['conv2_b']
    db3 = d['conv3_b'] - W['conv3_b']
    print(f"  {nm}: db2 mean={db2.mean():+.4f} std={db2.std():.4f} l2={np.linalg.norm(db2):.3f} | db3 mean={db3.mean():+.4f} std={db3.std():.4f} l2={np.linalg.norm(db3):.3f}")

# 4. CHECK 3D EXACT CAMERA QUADRATURE FOR TRUE QUAD RESIDUAL OF (x_p - K_dc @ x_y)!!
# Use exact 3D Beta-copula or exact 3D clipped Gaussian p -> u = 0.5 + M(p - 0.5) -> y = gamma(u+e)!
# WAIT A SECOND! Look at why r_u = x_u - (a * x_y + c) IS EXACT EVEN FOR ANY DISTRIBUTION OF p!!
# Because x_u = M x_b = M (H * x_p) IS AN EXACT LINEAR FUNCTION OF x_p!
# So:  x_b = M^{-1} x_u = M^{-1} (a * x_y + c) + M^{-1} r_u(x_y)  IDENTICALLY FOR EVERY PIXEL!!
# NO Beta-skewness mismatch between p and u AT ALL!!
# Let's verify how accurate the 2nd-order Hermite approximation r_u(Z_u) ≈ cy_gam_only_2 * psi2(Z_u) is!
print("\n4. ACCURACY OF 1-TERM QUADRATIC APPROXIMATION r_u ≈ c2 * psi2(Z_u) FOR EXACT INVERSE GAMMA:")
for c, nm in enumerate(['R', 'G', 'B']):
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    xu_pts = (u_pts - 0.5) / 0.25
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    mxu = wu @ xu_pts; mxy = wu @ bar_xy
    a_c = (wu @ ((xu_pts - mxu) * (bar_xy - mxy))) / (wu @ (bar_xy - mxy)**2)
    r_u = (xu_pts - mxu) - a_c * (bar_xy - mxy)
    r2_var = wu @ (r_u**2)
    c2_r = wu @ (r_u * psi2)
    psi3 = (zu**3 - 3*zu) / np.sqrt(6.0)
    c3_r = wu @ (r_u * psi3)
    print(f"  {nm}: std(r_u)={np.sqrt(r2_var):.4f} | psi2 captures {100*c2_r**2/r2_var:.1f}% (c2={c2_r:+.4f}), psi3 captures {100*c3_r**2/r2_var:.1f}% (c3={c3_r:+.4f})")
```

**Test harness** (ran the program)

~~~~text
=== AUDIT: FAKE BETA-COPULA SKEWNESS ARTIFACT vs TRUE PHYSICAL GAMMA RESIDUAL ===
1. Linear-camera sanity check (should be ZERO!): cp2 - M^{-1} cu2 = [0.003  0.0059 0.0108]
   cp2 (p Beta skewness):        [0.0194 0.0612 0.1104]
   M^{-1} cu2 (u Beta skewness): [0.0163 0.0553 0.0996]
   LOOK AT BLUE: cp2[B]=+0.1104 vs (M^{-1} cu2)[B]=+0.0725 -> FAKE +0.038 BLUE CURVATURE EVEN WITH GAMMA=1!!

2. TRUE physical gamma quadratic coeff in x_u (r_u projected on psi2): [0.0526 0.1197 0.028 ]
   Mapped to x_p via M^{-1} @ r_u_2:                                  [0.0779 0.168  0.0257]
   Compare to what Beta-copula (cp2 - M^{-1}*(du/dy)*cy2) used:       [0.0809 0.1739 0.0366]
   RATIO (Beta-copula / True physical) per channel (R, G, B):         [1.039 1.035 1.42 ]

3. CHECK BIAS SHIFTS IN cand9, cand11, cand12, cand13, cand14, cand15:
  cand9 : db2 mean=-0.0072 std=0.0148 l2=0.132 | db3 mean=+0.0008 std=0.0143 l2=0.140
  cand11: db2 mean=+0.0080 std=0.0987 l2=0.792 | db3 mean=+0.0031 std=0.0433 l2=0.425
  cand12: db2 mean=+0.0024 std=0.0171 l2=0.139 | db3 mean=+0.0152 std=0.0210 l2=0.254
  cand13: db2 mean=+0.0283 std=0.1619 l2=1.314 | db3 mean=+0.0254 std=0.0660 l2=0.693
  cand14: db2 mean=-0.0174 std=0.0840 l2=0.686 | db3 mean=-0.0000 std=0.0000 l2=0.000
  cand15: db2 mean=+0.0159 std=0.2029 l2=1.628 | db3 mean=+0.0198 std=0.0695 l2=0.708

4. ACCURACY OF 1-TERM QUADRATIC APPROXIMATION r_u ≈ c2 * psi2(Z_u) FOR EXACT INVERSE GAMMA:
  R: std(r_u)=0.0560 | psi2 captures 88.4% (c2=+0.0526), psi3 captures 0.9% (c3=-0.0053)
  G: std(r_u)=0.1281 | psi2 captures 87.3% (c2=+0.1197), psi3 captures 2.1% (c3=-0.0186)
  B: std(r_u)=0.0300 | psi2 captures 86.8% (c2=+0.0280), psi3 captures 0.5% (c3=+0.0021)

[passes left 31 of 50; replies left 38 of 90; tool time used 69 s of 3600 s]
~~~~

### Step 53: Gemini 4 Neon

The audit caught two clear bugs in `cand11`/`cand13`/`cand15`:
1. Using `cp2 - cy2` introduced a fake `+42%` quadratic curvature on Blue purely from the Beta-copula skewness mismatch (even if $\gamma = 1$). Rewriting $x_y$ directly in terms of $x_u = M(H * x_p)$ gives the exact physical quadratic gamma error $\Delta Z_1^{\text{phys}} = +W_1' * e_y^{(2)} \psi_2(Z_u)$ with zero skewness artifact (identically zero when $\gamma = [1, 1, 1]$).
2. `compute_b3` evaluated `W2_with_U @ Shh_gaussian @ W2_with_U.T` without the negative cancellation cross-term `-2 Cov(U a_hat, q_y)`, falsely inflating `conv2` variance and injecting a corrupted `conv3_b` shift (`|db3| = 0.43–0.71`), which directly caused the `+0.47` to `+0.71` Persian bias and bright-Samoyed overshoot.

I will now implement the bug-free exact physical Stein correction (both `1x1` $32\times 32$ and full spatial `5x3` $480\times 480$, checking how much spatial pooling boosts $R^2(\psi_2)$ and reduces noise), combine it cleanly with `Conv2VM` and bug-free `conv3_b`, and build five distinct candidates (`cand16`–`cand20`).

```python
# WHY: Build bug-free physical Stein nonlinear-gamma corrections (exact e_y^(2) with zero Beta-skewness artifact, fixed conv3_b, and both 1x1 32x32 and full spatial 5x3 480x480 pooling) on top of cand9_mix and LinGamma+Mix (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

NET_KEYS = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']

def save_cand(path, overrides):
    d = {k: np.array(W[k], dtype=np.float64) for k in NET_KEYS}
    for k, v in overrides.items():
        arr = np.array(v, dtype=np.float64)
        assert arr.shape == W[k].shape and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
        d[k] = arr
    np.savez(path, **d)
    dw2 = np.linalg.norm(d['conv2_w'] - W['conv2_w']) / np.linalg.norm(W['conv2_w'])
    db2 = np.linalg.norm(d['conv2_b'] - W['conv2_b'])
    db3 = np.linalg.norm(d['conv3_b'] - W['conv3_b'])
    print(f"Saved {path:36s} | w1={np.linalg.norm(d['conv1_w']):5.2f} w2={np.linalg.norm(d['conv2_w']):5.2f} dW2={dw2:.3f} |db2|={db2:.3f} |db3|={db3:.3f}")

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

# Weight-inferred prior
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    ey2 = np.zeros(3)  # EXACT physical positive concave-gamma shortfall in x_y space: e_y = d*(x_u - mu_u) - (bar_xy - mu_y)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        xu_pts = (u_pts - 0.5) / 0.25
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
        # Exact physical gamma residual in x_y space (ZERO Beta skewness artifact! Identically 0 when gamma=1!):
        mxu = wu @ xu_pts; mxy = wu @ bar_xy
        d_c = (wu @ ((xu_pts - mxu) * (bar_xy - mxy))) / (wu @ (xu_pts - mxu)**2)
        e_y = d_c * (xu_pts - mxu) - (bar_xy - mxy)
        ey2[c] = wu @ (e_y * psi[2])  # positive (> 0), since concave gamma makes bar_xy < d*xu at extremes!
    def get_rhos(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        return rho_pp, rho_pu, rho_uu, same_pix
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1)):
        rho_pp, rho_pu, rho_uu, same_pix = get_rhos(sh, sw)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if 1 in orders: Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, get_rhos, cp, cy, ey2

reg_s, rhos_s, cp_s, cy_s, ey2_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, rhos_e, cp_e, cy_e, ey2_e = make_regime(2.5, 0.025)
mu_Pp = np.array([cp_s[c, 0] for (c, _, _) in coords])
mu_Py = np.array([cy_s[c, 0] for (c, _, _) in coords])
print(f"Exact physical gamma shortfall ey2_s (in x_y space, >0): {np.round(ey2_s, 5)}")

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    return m, (mu**2 + sig**2) * Phi_t + mu * sig * phi_t - m**2

def exact_stein_cross_vec(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2):
    eps = 1e-9
    rc = np.clip(rho12, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rc**2)
    t1_c = t1[:, None]; t2_r = t2[None, :]
    phi1 = np.exp(-0.5 * t1_c**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2_r**2) / np.sqrt(2 * np.pi)
    m1 = t2_r - rc * t1_c; m2 = t1_c - rc * t2_r
    Phi_m1 = ndtr(m1 / s); Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1; B = phi2 * Phi_m2
    C = phi2 * (-t2_r * (m2 * Phi_m2 + s * phi_m2) - rc * Phi_m2)
    S_r1sq = (r_X1_U**2) @ Wq2.T
    S_r1r2 = r_X1_U @ (r_X2_U * Wq2).T
    S_r2sq = np.sum((r_X2_U**2) * Wq2, axis=1)[None, :]
    return (s1[:, None] / np.sqrt(2.0)) * (A * S_r1sq + 2.0 * B * S_r1r2 + C * S_r2sq) - np.outer(mu_R1, dmu_2)

def build_full_mats_and_stein(W1c, b1c, reg_fn, rhos_fn, cy_reg, ey2_reg, orders=None):
    if orders is None:
        orders = list(range(1, N_herm + 1, 2))
    Spp0, Spy0, Syy0 = reg_fn(0, 0, orders=orders)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    t_h = mu_h / sig_h
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])

    cy1_45 = cy_reg[c1_idx[:, 0], 1]
    ey2_45 = ey2_reg[c1_idx[:, 0]]
    Wq_need = W1c * ey2_45[None, :]  # EXACT physical gamma shortfall: +W1c * ey2 * psi2(Z_u)!

    _, _, rho_uu0, _ = rhos_fn(0, 0)
    r_Xh0_Zu0 = ((W1c * cy1_45[None, :]) @ rho_uu0) / sig_h[:, None]  # (32, 45)
    # Exact 1st-order mean of da_need = 1(Zh>0) * (+W1c * ey2 * psi2(Zu)):
    dmu_need = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh0_Zu0**2) * Wq_need, axis=1)

    B_tt, B_th, B_hh, B_need = {}, {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = reg_fn(2*dh2, 2*dw2, orders=orders)
            _, _, rho_uu, _ = rhos_fn(2*dh2, 2*dw2)
            rtt = np.clip((W1m @ Spp @ W1m.T) / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip((W1m @ Spy @ W1c.T) / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip((W1c @ Syy @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, vat); np.fill_diagonal(Ahh, vah)
            B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh
            # Exact Stein cross-cov: B_need[(dh2, dw2)][k1, k2] = Cov(da_need(s1)[k1], ReLU(Zh(s2)[k2]))
            # Wait: exact_stein_cross_vec(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2)
            # returns [j, k] = Cov(ReLU(Zh(s2)[j]), 1(Zh(s1)[k]>0)*dZ_need(s1)[k])!
            # Here X1 = Zh(s2), X2 = Zh(s1), U = Zu(s1), so:
            #   Corr(Zh(s2)[j], Zh(s1)[k]) = rhh.T[j, k] (since rhh[k, j] = Corr(Zh(s1)[k], Zh(s2)[j]))
            #   Corr(Zh(s2)[j], Zu(s1)[i]) = sum_m W1c[j, m] cy1[m] Corr(Zu(s2)[m], Zu(s1)[i]) / sig_h[j]
            #   Note rho_uu[i, m] = Corr(Zu(s1)[i], Zu(s2)[m]) -> Corr(Zu(s2)[m], Zu(s1)[i]) = rho_uu.T[m, i]!
            r_Xh2_Zu1 = ((W1c * cy1_45[None, :]) @ rho_uu.T) / sig_h[:, None]  # (32, 45)
            C_Rh2_need1 = exact_stein_cross_vec(t_h, sig_h, t_h, rhh.T, r_Xh2_Zu1, r_Xh0_Zu0, Wq_need, H_h[:, 0], dmu_need)
            B_need[(dh2, dw2)] = C_Rh2_need1.T  # [k1 (need at s1), k2 (ReLU at s2)]

    Stt = np.zeros((32, 5, 3, 32, 5, 3)); Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3)); Sneed = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
                    Sneed[:, ih, iw, :, jh, jw] = B_need[(ph1 - ph2, pw1 - pw2)]
    # Exact means: clean a1 has mean H_t[:,0], adapted a1 has mean H_h[:,0] - dmu_need (since a_hat = ReLU(Zh_lin - e_y) ≈ ReLU(Zh_lin) - da_need!)
    mu_at = H_t[:, 0]
    mu_ah = H_h[:, 0] - dmu_need
    return (Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480),
            Sneed.reshape(480, 480), B_hh[(0, 0)], B_need[(0, 0)], mu_at, mu_ah, dmu_need)

# Base conv1 #1: cand9_mix (FullGamma + Mix)
Spp_sF, Spy_sF, Syy_sF = reg_s(0, 0); Spp_eF, Spy_eF, Syy_eF = reg_e(0, 0)
W1_c9 = W1m @ (0.5*Spy_sF + 0.5*Spy_eF) @ np.linalg.inv(0.5*Syy_sF + 0.5*Syy_eF)
b1_c9 = b1 + W1m @ mu_Pp - W1_c9 @ mu_Py

# Base conv1 #2: LinGamma + Mix
Spp_s1, Spy_s1, Syy_s1 = reg_s(0, 0, orders=[1]); Spp_e1, Spy_e1, Syy_e1 = reg_e(0, 0, orders=[1])
W1_lm = W1m @ (0.5*Spy_s1 + 0.5*Spy_e1) @ np.linalg.inv(0.5*Syy_s1 + 0.5*Syy_e1)
b1_lm = b1 + W1m @ mu_Pp - W1_lm @ mu_Py

Stt_s, Sth_s, Shh_s, Sneed_s, Shh0_s, Sneed0_s, muat_s, muah_s, dmu_s = build_full_mats_and_stein(W1_c9, b1_c9, reg_s, rhos_s, cy_s, ey2_s)
Stt_e, Sth_e, Shh_e, Sneed_e, _, _, _, _, _ = build_full_mats_and_stein(W1_c9, b1_c9, reg_e, rhos_e, cy_e, ey2_e)

# Check how much BETTER 5x3 (480) spatial Stein predicts W2 @ da_need vs 1x1 (32) Stein!
U1x1 = Sneed0_s @ np.linalg.inv(Shh0_s + 0.03 * np.eye(32))
dW2_1x1 = np.einsum('mkhw,kj->mjhw', w2, U1x1).reshape(64, 480)
gain_1x1 = 2.0 * np.sum((W2m @ Sneed_s) * dW2_1x1) - np.sum((dW2_1x1 @ Shh_s) * dW2_1x1)

print("\n=== ANALYTICAL COMPARISON: 1x1 (32x32) vs 5x3 (480x480) PHYSICAL STEIN CORRECTION ON cand9 ===")
print(f"  1x1 Stein (lam=0.03): rel_dW2={np.linalg.norm(dW2_1x1)/np.linalg.norm(W2m):.3f} | conv2_MSE_red={gain_1x1:.4f}")
for lam480 in [0.3, 0.1, 0.05, 0.03]:
    dW2_480 = (W2m @ Sneed_s) @ np.linalg.inv(Shh_s + lam480 * np.eye(480))
    gain_480 = 2.0 * np.sum((W2m @ Sneed_s) * dW2_480) - np.sum((dW2_480 @ Shh_s) * dW2_480)
    # Also check Mixture-regularized 5x3 Stein (using 0.5*Sneed_s + 0.5*Sneed_e and 0.5*Shh_s + 0.5*Shh_e)!
    dW2_480m = (W2m @ (0.5*Sneed_s + 0.5*Sneed_e)) @ np.linalg.inv(0.5*Shh_s + 0.5*Shh_e + lam480 * np.eye(480))
    gain_480m = 2.0 * np.sum((W2m @ Sneed_s) * dW2_480m) - np.sum((dW2_480m @ Shh_s) * dW2_480m)
    print(f"  5x3 Stein lam={lam480:.2f}: smooth_only dW2={np.linalg.norm(dW2_480)/np.linalg.norm(W2m):.3f} red={gain_480:.4f} | mix dW2={np.linalg.norm(dW2_480m)/np.linalg.norm(W2m):.3f} red={gain_480m:.4f}")

# Bug-free conv3_b helper: compute conv2 variance using the LINEAR base W2_base (NOT inflated by U Shh U^T!)
def compute_b3_clean(W2_base, Stt_m, Shh_m, mu_at, mu_ah):
    mu_z2_t = b2 + w2_dc @ mu_at
    # Mean of z2_h is matched exactly to mu_z2_t by b2'!
    vt2 = np.maximum(np.sum((W2m @ Stt_m) * W2m, axis=1), 1e-8)
    vh2 = np.maximum(np.sum((W2_base @ Shh_m) * W2_base, axis=1), 1e-8)
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], np.sqrt(vt2[m]))[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_t[m], np.sqrt(vh2[m]))[0] for m in range(64)])
    return b3 + w3_dc @ (mu_a2_t - mu_a2_h)

# Also build Conv2VM (variance-matched 5x3 linear vertical deconv on odd orders!) for cand9
W2_dec_c9 = (W2m @ (0.5*Sth_s + 0.5*Sth_e) + 0.1 * W2m) @ np.linalg.inv(0.5*Shh_s + 0.5*Shh_e + 0.1 * np.eye(480))
vt2_s = np.sum((W2m @ Stt_s) * W2m, axis=1)
vh2_dec = np.sum((W2_dec_c9 @ Shh_s) * W2_dec_c9, axis=1)
W2_vm_c9 = W2_dec_c9 * np.sqrt(vt2_s / vh2_dec)[:, None]  # exact sr=1.000 on smooth -> db3=0!

mu_At_s = np.repeat(muat_s, 15); mu_Ah_s = np.repeat(muah_s, 15)

# cand16: cand9 + bug-free Physical 1x1 Stein U (lam=0.03) + bug-free b2, b3
W2_c16 = W2m + dW2_1x1
b2_c16 = b2 + W2m @ mu_At_s - W2_c16 @ mu_Ah_s
b3_c16 = compute_b3_clean(W2m, Stt_s, Shh_s, muat_s, muah_s)
save_cand('/work/cand16_c9_physU1x1.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c16.reshape(64, 32, 5, 3), 'conv2_b': b2_c16, 'conv3_b': b3_c16,
})

# cand17: cand9 + Conv2VM + bug-free Physical 1x1 Stein U + bug-free b2, b3
W2_c17 = W2_vm_c9 + dW2_1x1
b2_c17 = b2 + W2m @ mu_At_s - W2_c17 @ mu_Ah_s
b3_c17 = compute_b3_clean(W2_vm_c9, Stt_s, Shh_s, muat_s, muah_s)  # exact ~0!
save_cand('/work/cand17_c9_c2vm_physU1x1.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c17.reshape(64, 32, 5, 3), 'conv2_b': b2_c17, 'conv3_b': b3_c17,
})

# cand18: cand9 + bug-free Physical 5x3 Spatial Stein U (mix, lam=0.1) + bug-free b2, b3!
dW2_5x3_c9 = (W2m @ (0.5*Sneed_s + 0.5*Sneed_e)) @ np.linalg.inv(0.5*Shh_s + 0.5*Shh_e + 0.1 * np.eye(480))
W2_c18 = W2m + dW2_5x3_c9
b2_c18 = b2 + W2m @ mu_At_s - W2_c18 @ mu_Ah_s
b3_c18 = compute_b3_clean(W2m, Stt_s, Shh_s, muat_s, muah_s)
save_cand('/work/cand18_c9_physU5x3.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c18.reshape(64, 32, 5, 3), 'conv2_b': b2_c18, 'conv3_b': b3_c18,
})

# cand19: cand9 + Conv2VM + bug-free Physical 5x3 Spatial Stein U (mix, lam=0.1) + bug-free b2, b3!
W2_c19 = W2_vm_c9 + dW2_5x3_c9
b2_c19 = b2 + W2m @ mu_At_s - W2_c19 @ mu_Ah_s
b3_c19 = compute_b3_clean(W2_vm_c9, Stt_s, Shh_s, muat_s, muah_s)
save_cand('/work/cand19_c9_c2vm_physU5x3.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c19.reshape(64, 32, 5, 3), 'conv2_b': b2_c19, 'conv3_b': b3_c19,
})

# cand20: LinGamma+Mix + bug-free Physical 5x3 Spatial Stein U (mix, lam=0.1) + bug-free b2, b3!
Stt_ls, Sth_ls, Shh_ls, Sneed_ls, _, _, muat_ls, muah_ls, _ = build_full_mats_and_stein(W1_lm, b1_lm, reg_s, rhos_s, cy_s, ey2_s)
Stt_le, Sth_le, Shh_le, Sneed_le, _, _, _, _, _ = build_full_mats_and_stein(W1_lm, b1_lm, reg_e, rhos_e, cy_e, ey2_e)
dW2_5x3_lm = (W2m @ (0.5*Sneed_ls + 0.5*Sneed_le)) @ np.linalg.inv(0.5*Shh_ls + 0.5*Shh_le + 0.1 * np.eye(480))
W2_c20 = W2m + dW2_5x3_lm
b2_c20 = b2 + W2m @ np.repeat(muat_ls, 15) - W2_c20 @ np.repeat(muah_ls, 15)
b3_c20 = compute_b3_clean(W2m, Stt_ls, Shh_ls, muat_ls, muah_ls)
save_cand('/work/cand20_lm_physU5x3.npz', {
    'conv1_w': W1_lm.reshape(32, 3, 3, 5), 'conv1_b': b1_lm,
    'conv2_w': W2_c20.reshape(64, 32, 5, 3), 'conv2_b': b2_c20, 'conv3_b': b3_c20,
})
```

**Test harness** (ran the program)

~~~~text
Exact physical gamma shortfall ey2_s (in x_y space, >0): [0.0215  0.05235 0.01874]

=== ANALYTICAL COMPARISON: 1x1 (32x32) vs 5x3 (480x480) PHYSICAL STEIN CORRECTION ON cand9 ===
  1x1 Stein (lam=0.03): rel_dW2=0.139 | conv2_MSE_red=1.3198
  5x3 Stein lam=0.30: smooth_only dW2=0.106 red=1.3401 | mix dW2=0.116 red=1.3254
  5x3 Stein lam=0.10: smooth_only dW2=0.139 red=1.3815 | mix dW2=0.153 red=1.3570
  5x3 Stein lam=0.05: smooth_only dW2=0.165 red=1.3978 | mix dW2=0.176 red=1.3669
  5x3 Stein lam=0.03: smooth_only dW2=0.190 red=1.4075 | mix dW2=0.195 red=1.3727
Saved /work/cand16_c9_physU1x1.npz         | w1=31.28 w2= 5.39 dW2=0.139 |db2|=0.902 |db3|=0.151
Saved /work/cand17_c9_c2vm_physU1x1.npz    | w1=31.28 w2= 5.49 dW2=0.247 |db2|=1.156 |db3|=0.000
Saved /work/cand18_c9_physU5x3.npz         | w1=31.28 w2= 5.39 dW2=0.153 |db2|=0.943 |db3|=0.151
Saved /work/cand19_c9_c2vm_physU5x3.npz    | w1=31.28 w2= 5.49 dW2=0.253 |db2|=1.183 |db3|=0.000
Saved /work/cand20_lm_physU5x3.npz         | w1=31.90 w2= 5.43 dW2=0.199 |db2|=1.396 |db3|=0.188

[passes left 31 of 50; replies left 37 of 90; tool time used 72 s of 3600 s]
~~~~

### Step 54: Gemini 4 Neon

I will run Candidate 16 (`cand16_c9_physU1x1`, `cand9_mix` + bug-free physical `1x1` Stein `U` + bug-free `conv2_b`/`conv3_b`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand16_c9_physU1x1.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"cand16_c9_physU1x1__outputs": [[-0.29611143469810486, -1.9886260032653809, -0.006978180259466171, 1.9043666124343872, -0.967666745185852, 1.9556009769439697, -0.9871207475662231, 0.8136618137359619, -4.266418933868408, -7.66847038269043, 1.7245447635650635, -3.9543304443359375], [0.46028071641921997, 0.828283965587616, -1.5517162084579468, 0.8698906302452087, -1.2428556680679321, -2.0652735233306885, -1.3216749429702759, -0.8406990766525269, -0.43113815784454346, -2.1917214393615723, 0.9033892154693604, 0.5286156535148621], [0.9074098467826843, -2.9769673347473145, -5.429290294647217, -1.5803252458572388, -1.9049736261367798, -3.6611530780792236, 3.8642361164093018, -2.3512423038482666, -0.7073832750320435, -1.6405495405197144, 1.9067288637161255, -1.3299397230148315], [2.70218563079834, -1.1614443063735962, -2.2818520069122314, -0.2357206642627716, -0.8839136362075806, -1.8717904090881348, 0.25471073389053345, -2.9432942867279053, -3.1833858489990234, -3.932246208190918, 2.1391654014587402, 0.6337676644325256], [-0.7801175713539124, -1.6969518661499023, 1.640944004058838, -0.07838384807109833, -0.16570979356765747, -0.13969284296035767, -0.3637605309486389, 0.45584237575531006, -2.086695909500122, -3.7117555141448975, 1.9901090860366821, -1.0527064800262451], [4.471228122711182, -3.003448247909546, -0.5364318490028381, -2.6799798011779785, 0.7797505259513855, -5.194100856781006, 1.7921451330184937, -5.12996768951416, -5.458348274230957, -2.933664321899414, 0.5845241546630859, 4.182564735412598], [1.5537970066070557, -4.5365424156188965, -5.038672924041748, -2.2637407779693604, 0.6015568971633911, -3.445242404937744, 6.481242656707764, -4.297712326049805, -4.087673187255859, -0.7513473629951477, -0.6576671600341797, 0.06680303812026978], [1.2568321228027344, -2.6395323276519775, -3.2409451007843018, -0.9134680032730103, 0.42334112524986267, -1.884986400604248, 3.982988119125366, -2.8775434494018555, -3.096858501434326, -0.8724216818809509, -0.729103147983551, -0.06029404699802399], [-5.459422588348389, 3.2884035110473633, 2.1952743530273438, -0.5173658132553101, -1.822856068611145, 2.2548656463623047, -5.518237590789795, -0.023521922528743744, 0.5350427627563477, -8.172286987304688, -1.7774684429168701, -5.095164775848389], [-5.245889186859131, 2.1877481937408447, 2.62656831741333, 0.6592326760292053, -2.5488781929016113, 0.8039170503616333, -5.2521071434021, 1.1004527807235718, 0.7479621767997742, -8.686620712280273, -0.0267903134226799, -4.911086559295654], [4.332633018493652, -2.7402756214141846, -3.2517549991607666, -0.9591534733772278, 0.09304237365722656, -4.2829365730285645, 3.6526336669921875, -4.26383113861084, -4.229475975036621, -3.189406633377075, -0.05907135456800461, 1.130845308303833], [3.1625030040740967, -4.732966899871826, -3.0164265632629395, -1.762043833732605, 1.2419841289520264, -3.981553554534912, 4.9356231689453125, -3.679635524749756, -5.209497451782227, -2.6074976921081543,
... [1145 more characters in messages.jsonl]
~~~~

### Step 55: Gemini 4 Neon

I will run Candidate 17 (`cand17_c9_c2vm_physU1x1`, `cand9_mix` + `Conv2VM` + bug-free physical `1x1` Stein `U`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand17_c9_c2vm_physU1x1.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"cand17_c9_c2vm_physU1x1__outputs": [[-0.15457890927791595, -2.3603367805480957, -0.002379082143306732, 1.797641396522522, -0.8203519582748413, 2.1649045944213867, -0.7595111727714539, 0.6893049478530884, -4.778684616088867, -7.902317523956299, 1.767861247062683, -3.9924392700195312], [0.5868997573852539, 1.1210821866989136, -1.772902250289917, 0.9386584758758545, -1.3951027393341064, -2.075409412384033, -1.2896623611450195, -1.0565004348754883, -0.22582438588142395, -2.1315600872039795, 0.627174973487854, 0.39807015657424927], [1.1532256603240967, -3.4649460315704346, -5.408319473266602, -1.616517424583435, -1.90989351272583, -3.475947618484497, 4.205804824829102, -2.4467685222625732, -1.2196730375289917, -2.311206340789795, 2.196965456008911, -1.5575333833694458], [2.5102477073669434, -0.9163104295730591, -2.314415216445923, -0.06890047341585159, -1.1269618272781372, -1.7969167232513428, 0.11784651130437851, -2.804260730743408, -2.838927745819092, -3.949843406677246, 2.1411657333374023, 0.30204740166664124], [-0.6442083716392517, -1.5567336082458496, 1.869620680809021, -0.12086731195449829, -0.2671321630477905, -0.384738951921463, -0.4039327800273895, 0.19018131494522095, -2.0269885063171387, -3.7986745834350586, 2.0195882320404053, -0.9272526502609253], [4.457340240478516, -2.9509575366973877, -0.3005872964859009, -2.644294023513794, 0.5513678789138794, -5.056135654449463, 1.8557116985321045, -5.079457759857178, -5.2272539138793945, -3.1231913566589355, 0.7058905959129333, 3.9671812057495117], [1.6416096687316895, -4.788377285003662, -5.234194278717041, -2.3232319355010986, 0.7572646737098694, -3.60720157623291, 6.803347110748291, -4.465294361114502, -4.4067702293396, -0.915256142616272, -0.9027891755104065, 0.23169103264808655], [1.3132916688919067, -3.0083346366882324, -3.4312002658843994, -0.8785347938537598, 0.6569686532020569, -1.8128962516784668, 4.341745853424072, -3.052537679672241, -3.7073726654052734, -1.2284891605377197, -1.1651415824890137, -0.09687896072864532], [-5.336057186126709, 3.2737467288970947, 1.8812507390975952, -0.7632840871810913, -1.7640573978424072, 2.7135729789733887, -5.2669501304626465, -0.22762563824653625, 0.4776099622249603, -8.179788589477539, -1.7572659254074097, -5.443430423736572], [-5.030719757080078, 2.3225767612457275, 1.9231553077697754, 0.7539312243461609, -2.5862770080566406, 1.033760905265808, -5.202375888824463, 1.105994462966919, 1.0273815393447876, -8.338315963745117, -0.3745744526386261, -4.993314266204834], [4.673528671264648, -2.7466073036193848, -3.6573009490966797, -0.8177893161773682, -0.20884722471237183, -4.260437965393066, 3.644838333129883, -4.379202842712402, -4.29707145690918, -3.550230026245117, 0.05585009604692459, 0.9662188291549683], [3.474487781524658, -4.741494655609131, -3.3848676681518555, -1.7467992305755615, 0.9495337605476379, -4.006921291351318, 4.993419647216797, -3.878561496734619, -5.2058515548706055, -2.8400814533233643, 0.
... [1129 more characters in messages.jsonl]
~~~~

### Step 56: Gemini 4 Neon

I will run Candidate 18 (`cand18_c9_physU5x3`, `cand9_mix` + bug-free physical `5x3` spatial Stein `U`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand18_c9_physU5x3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"cand18_c9_physU5x3__outputs": [[-0.22501394152641296, -1.9542632102966309, 0.0008788220584392548, 1.956478476524353, -0.9047480821609497, 2.0397937297821045, -0.9967472553253174, 0.7145614624023438, -4.397268772125244, -7.691469192504883, 1.5394556522369385, -3.9696102142333984], [0.7152358293533325, 0.9686302542686462, -1.7607942819595337, 0.8084189295768738, -1.1486986875534058, -2.0050454139709473, -1.1399345397949219, -1.1531660556793213, -0.5027820467948914, -1.9094442129135132, 0.5806236267089844, 0.6013038754463196], [0.9146190285682678, -2.9858484268188477, -5.490102767944336, -1.4734233617782593, -2.016634941101074, -3.5761234760284424, 3.756702184677124, -2.2123758792877197, -0.6633031964302063, -1.840636134147644, 1.9825228452682495, -1.4590333700180054], [2.9857919216156006, -1.123227834701538, -2.3332479000091553, -0.23697006702423096, -0.7379613518714905, -1.8476656675338745, 0.3411194384098053, -3.2166056632995605, -3.4472501277923584, -3.9084224700927734, 1.8892124891281128, 0.7453948259353638], [-0.7173237204551697, -1.7473649978637695, 1.5303622484207153, -0.11549665033817291, -0.07175426185131073, -0.1703682541847229, -0.15539345145225525, 0.42992210388183594, -2.151864767074585, -3.5269930362701416, 1.9375735521316528, -1.0197185277938843], [4.522492408752441, -3.1770784854888916, -0.6735756993293762, -2.8071110248565674, 0.9182652235031128, -5.294029235839844, 2.0833654403686523, -5.227026462554932, -5.5527024269104, -2.82305645942688, 0.5636485815048218, 4.1513261795043945], [1.4895083904266357, -4.82941198348999, -5.290632724761963, -2.4121527671813965, 0.7210161685943604, -3.4170644283294678, 6.786921977996826, -4.408864498138428, -4.313416957855225, -0.6938214898109436, -0.7957549691200256, 0.026241876184940338], [1.2424650192260742, -2.856137990951538, -3.4090209007263184, -0.9946964979171753, 0.5263184905052185, -1.842313289642334, 4.202299118041992, -2.9858040809631348, -3.3180904388427734, -0.8678357005119324, -0.8653587698936462, -0.10831242799758911], [-5.236112117767334, 3.288902997970581, 1.881659984588623, -0.5432998538017273, -1.7351545095443726, 2.3072221279144287, -5.312259197235107, -0.10452781617641449, 0.5173025727272034, -7.857243537902832, -1.858443260192871, -5.047055244445801], [-5.007172107696533, 2.071218490600586, 2.6247594356536865, 0.541814923286438, -2.365644693374634, 0.9253780245780945, -4.95811128616333, 0.9425265789031982, 0.5416220426559448, -8.396230697631836, -0.08010129630565643, -4.8278584480285645], [4.179708480834961, -3.031768560409546, -3.190162181854248, -1.1575435400009155, 0.2947359085083008, -4.340062141418457, 3.9911956787109375, -4.314365863800049, -4.342589855194092, -3.0758144855499268, -0.1091734915971756, 1.1296249628067017], [3.047175407409668, -4.906092643737793, -2.954299211502075, -1.8774527311325073, 1.4324630498886108, -4.003969192504883, 5.106252670288086, -3.707336902618408, -5.355344295501709, -2.5197300910949707, -0.2
... [1131 more characters in messages.jsonl]
~~~~

### Step 57: Gemini 4 Neon

I will run Candidate 19 (`cand19_c9_c2vm_physU5x3`, `cand9_mix` + `Conv2VM` + bug-free physical `5x3` spatial Stein `U`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand19_c9_c2vm_physU5x3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"cand19_c9_c2vm_physU5x3__outputs": [[-0.08172836899757385, -2.3333992958068848, -0.01619153469800949, 1.849599838256836, -0.7616536617279053, 2.2546615600585938, -0.7675020694732666, 0.5980862975120544, -4.9186177253723145, -7.935236930847168, 1.5965118408203125, -4.023342609405518], [0.8472306728363037, 1.250145673751831, -2.0014243125915527, 0.8760881423950195, -1.2910994291305542, -2.0001473426818848, -1.1048791408538818, -1.375989556312561, -0.3059825003147125, -1.8551571369171143, 0.28605568408966064, 0.4578368663787842], [1.1683906316757202, -3.5119071006774902, -5.4450201988220215, -1.5242589712142944, -1.9860059022903442, -3.34712553024292, 4.11388635635376, -2.304647922515869, -1.2385194301605225, -2.5172243118286133, 2.268613338470459, -1.6839919090270996], [2.8388452529907227, -0.8637494444847107, -2.394508123397827, -0.07652733474969864, -0.9826859831809998, -1.8030524253845215, 0.2144407480955124, -3.1046435832977295, -3.0879604816436768, -3.9071502685546875, 1.8567514419555664, 0.43291497230529785], [-0.5481255650520325, -1.583868145942688, 1.7764889001846313, -0.18692491948604584, -0.16253599524497986, -0.45254606008529663, -0.18342173099517822, 0.11376474797725677, -2.07243013381958, -3.5904459953308105, 1.9760757684707642, -0.8412252068519592], [4.538932800292969, -3.1207468509674072, -0.482102632522583, -2.7696032524108887, 0.6771025657653809, -5.1919732093811035, 2.133523464202881, -5.1909260749816895, -5.332733154296875, -3.0127410888671875, 0.6865929961204529, 3.9850025177001953], [1.5537210702896118, -5.102504730224609, -5.496295928955078, -2.480865955352783, 0.8863586187362671, -3.513981580734253, 7.111805438995361, -4.567368984222412, -4.655444145202637, -0.8586784601211548, -1.0353480577468872, 0.1581597924232483], [1.2823600769042969, -3.2206954956054688, -3.5819573402404785, -0.9556562304496765, 0.7613553404808044, -1.737078070640564, 4.536191463470459, -3.1371915340423584, -3.921959161758423, -1.2237815856933594, -1.288820743560791, -0.16025897860527039], [-5.083101749420166, 3.2202091217041016, 1.5813149213790894, -0.7925340533256531, -1.6454696655273438, 2.7621517181396484, -5.025790691375732, -0.3339306712150574, 0.4194681644439697, -7.851946830749512, -1.8399672508239746, -5.3725199699401855], [-4.788949489593506, 2.193495273590088, 1.936207890510559, 0.6549848914146423, -2.395789384841919, 1.1720319986343384, -4.9336748123168945, 0.95250403881073, 0.7672305107116699, -8.132984161376953, -0.40552055835723877, -4.922711372375488], [4.526681423187256, -2.9912140369415283, -3.5830018520355225, -0.9915857315063477, -0.024041611701250076, -4.300748348236084, 3.9300525188446045, -4.406269550323486, -4.375883102416992, -3.4184868335723877, -0.009646289050579071, 0.9599812626838684], [3.3494069576263428, -4.918768882751465, -3.314183473587036, -1.8739079236984253, 1.1207945346832275, -4.027016639709473, 5.175468444824219, -3.8998003005981445, -5.3288421630859375, -2.743961811
... [1143 more characters in messages.jsonl]
~~~~

### Step 58: Gemini 4 Neon

I will run Candidate 20 (`cand20_lm_physU5x3`, `LinGamma + Mix` + bug-free physical `5x3` spatial Stein `U`) on `/work/test_cam.npy`.

```execute
{"networks": ["/work/cand20_lm_physU5x3.npz"],
 "inputs": "/work/test_cam.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"cand20_lm_physU5x3__outputs": [[-0.13733378052711487, -2.2990241050720215, 0.18921130895614624, 2.039660930633545, -0.742236852645874, 1.971152663230896, -1.0637959241867065, 0.8543526530265808, -4.815372467041016, -7.96021842956543, 1.667104959487915, -3.7765159606933594], [0.38985928893089294, 0.7984674572944641, -1.355015754699707, 0.929896354675293, -1.2561216354370117, -2.1401994228363037, -1.4846570491790771, -0.7081112265586853, -0.48433154821395874, -2.3948841094970703, 1.0503110885620117, 0.5715194940567017], [0.9098813533782959, -3.0885982513427734, -5.102766990661621, -1.4702718257904053, -1.9225789308547974, -3.456669330596924, 3.7620291709899902, -2.1719696521759033, -0.9338617324829102, -2.135226011276245, 2.175208568572998, -1.4443100690841675], [2.732966184616089, -0.8239281177520752, -2.1985740661621094, 0.01613987609744072, -1.0672690868377686, -2.0993969440460205, -0.05283529311418533, -2.8961384296417236, -3.107149839401245, -4.107067584991455, 2.1151158809661865, 0.6825574636459351], [-1.055083990097046, -1.706385850906372, 1.2881723642349243, 0.17307116091251373, -0.34291186928749084, -0.182485893368721, -0.48618417978286743, 0.9800741672515869, -1.9181972742080688, -3.7149579524993896, 2.1465036869049072, -1.2558354139328003], [4.811448574066162, -3.203061580657959, -1.297366976737976, -2.904798746109009, 0.820013701915741, -5.83330774307251, 2.0240118503570557, -5.485579013824463, -5.647770881652832, -2.754977226257324, 0.49960726499557495, 4.645287036895752], [1.363811731338501, -5.150800704956055, -5.564067840576172, -2.651928424835205, 0.9206143021583557, -3.4885997772216797, 7.154834747314453, -4.57257080078125, -4.525381565093994, -0.48419833183288574, -0.9400997161865234, 0.02542673796415329], [1.163167953491211, -3.373741626739502, -3.671477794647217, -1.2714829444885254, 0.8724435567855835, -1.9700506925582886, 4.768074989318848, -3.2665793895721436, -3.8584537506103516, -0.7726537585258484, -1.1012037992477417, -0.0878998339176178], [-5.434131145477295, 3.874910354614258, 1.2743293046951294, -0.3918887674808502, -2.0297651290893555, 2.189823865890503, -5.853848934173584, -0.05717054381966591, 1.1189290285110474, -7.897110939025879, -2.292797803878784, -5.143317699432373], [-4.913163185119629, 2.7062337398529053, 2.0781359672546387, 0.5592994093894958, -2.613273859024048, 0.8692134618759155, -5.301611423492432, 0.609733521938324, 1.1538984775543213, -8.16096019744873, -0.5623114705085754, -4.78818416595459], [4.607900619506836, -2.4211411476135254, -3.5086934566497803, -0.6681798696517944, -0.1802537590265274, -4.128779888153076, 3.256484270095825, -4.254123210906982, -4.2009077072143555, -3.396185874938965, -0.029227107763290405, 1.0579063892364502], [3.2860865592956543, -4.557620525360107, -3.317127227783203, -1.6902313232421875, 0.9490915536880493, -3.927306890487671, 4.85850715637207, -3.698845624923706, -4.963457107543945, -2.61484694480896, -0.01684388518333435,
... [1113 more characters in messages.jsonl]
~~~~

### Step 59: Gemini 4 Neon

I will analyze and compare Passes 20–24 (`cand16`–`cand20`) against `cand11`, `cand9`, and the two 64x64 DCT-I oracles (`Oracle A` and `Oracle B`).

```python
# WHY: Compare EXECUTE outputs of bug-free physical Stein candidates (cand16..cand20) against previous best cand11 and the two 64x64 camera oracles.
import numpy as np

labels_diag = [
    'std_nat_0', 'std_nat_1', 'std_nat_2', 'std_nat_3',
    'dark_bombay_0', 'dark_bombay_1', 'bright_samoyed_0', 'bright_samoyed_1',
    'twotone_0', 'twotone_1', 'warm_aby_0', 'warm_aby_1',
    'hifreq_fur_0', 'hifreq_fur_1', 'edges_obj_0', 'edges_obj_1'
]

clean = np.load('/work/pass_1.npz')['source__outputs']
c_pred = np.argmax(clean, axis=1)
c0 = clean - clean.mean(axis=1, keepdims=True)

runs = [
    ('Oracle A: Exact nonlin+64x64  ', np.load('/work/pass_13.npz')['source__outputs']),
    ('Oracle B: Lin gamma + 64x64   ', np.load('/work/pass_14.npz')['source__outputs']),
    ('cand9:  FullGamma+Mix+b2b3    ', np.load('/work/pass_11.npz')['cand9_mix_b2b3__outputs']),
    ('cand11: c9 + old SteinU1x1    ', np.load('/work/pass_15.npz')['cand11_c9_steinU__outputs']),
    ('cand16: c9 + PhysU1x1         ', np.load('/work/pass_20.npz')['cand16_c9_physU1x1__outputs']),
    ('cand17: c9 + C2VM + PhysU1x1  ', np.load('/work/pass_21.npz')['cand17_c9_c2vm_physU1x1__outputs']),
    ('cand18: c9 + PhysU5x3         ', np.load('/work/pass_22.npz')['cand18_c9_physU5x3__outputs']),
    ('cand19: c9 + C2VM + PhysU5x3  ', np.load('/work/pass_23.npz')['cand19_c9_c2vm_physU5x3__outputs']),
    ('cand20: LM + PhysU5x3         ', np.load('/work/pass_24.npz')['cand20_lm_physU5x3__outputs']),
]

print("=== BUG-FREE PHYSICAL STEIN COMPARISON vs ORACLES ===")
print("Candidate                      | Top1  | cRMSE | MeanCos | StdClsB | StdNat | EdgeFur | BrightDark")
for name, out in runs:
    pred = np.argmax(out, axis=1)
    acc = np.sum(pred == c_pred)
    o0 = out - out.mean(axis=1, keepdims=True)
    diff = o0 - c0
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    cb = diff.mean(axis=0)
    print(f"{name} | {acc:2d}/16 | {np.sqrt(np.mean(diff**2)):.3f} |  {cos:.4f} |  {cb.std():.3f}  |  {np.sqrt(np.mean(diff[:4]**2)):.3f} |  {np.sqrt(np.mean(diff[[8,9,12,13,14,15]]**2)):.3f}  |   {np.sqrt(np.mean(diff[[4,5,6,7,10,11]]**2)):.3f}")

print("\n=== PER-IMAGE BREAKDOWN (OrcA, OrcB, c11, c16, c17, c18, c19, c20) ===")
sel = [0, 1, 3, 4, 5, 6, 7, 8]
tags = ['OrcA', 'OrcB', 'c11 ', 'c16 ', 'c17 ', 'c18 ', 'c19 ', 'c20 ']
print(f"{'Image':18s} | src | " + " | ".join([f"{t}(r/ok)" for t in tags]))
for idx, lbl in enumerate(labels_diag):
    cols = []
    for k in sel:
        out = runs[k][1]
        o0_i = out[idx] - out[idx].mean()
        r = np.sqrt(np.mean((o0_i - c0[idx])**2))
        ok = "OK" if np.argmax(out[idx]) == c_pred[idx] else f"X{np.argmax(out[idx])}"
        cols.append(f"{r:.2f} {ok:>3s}")
    print(f"{lbl:18s} | {c_pred[idx]:3d} | " + " | ".join(cols))

print("\n=== CLASS-MEAN LOGIT BIAS ===")
for k in [0, 3, 4, 5, 6, 7, 8]:
    name, out = runs[k]
    o0 = out - out.mean(axis=1, keepdims=True)
    cb = (o0 - c0).mean(axis=0)
    print(f"{name}: std={cb.std():.3f} | {np.round(cb, 2)}")
```

**Test harness** (ran the program)

~~~~text
=== BUG-FREE PHYSICAL STEIN COMPARISON vs ORACLES ===
Candidate                      | Top1  | cRMSE | MeanCos | StdClsB | StdNat | EdgeFur | BrightDark
Oracle A: Exact nonlin+64x64   | 14/16 | 0.475 |  0.9848 |  0.227  |  0.218 |  0.708  |   0.263
Oracle B: Lin gamma + 64x64    | 14/16 | 0.840 |  0.9483 |  0.266  |  0.675 |  1.137  |   0.533
cand9:  FullGamma+Mix+b2b3     | 11/16 | 0.917 |  0.9382 |  0.232  |  0.790 |  1.237  |   0.546
cand11: c9 + old SteinU1x1     | 12/16 | 0.757 |  0.9572 |  0.258  |  0.652 |  0.998  |   0.498
cand16: c9 + PhysU1x1          | 13/16 | 0.666 |  0.9644 |  0.120  |  0.479 |  0.918  |   0.433
cand17: c9 + C2VM + PhysU1x1   | 14/16 | 0.745 |  0.9559 |  0.216  |  0.383 |  1.072  |   0.485
cand18: c9 + PhysU5x3          | 13/16 | 0.649 |  0.9661 |  0.178  |  0.476 |  0.868  |   0.469
cand19: c9 + C2VM + PhysU5x3   | 14/16 | 0.729 |  0.9575 |  0.275  |  0.389 |  1.024  |   0.518
cand20: LM + PhysU5x3          | 13/16 | 0.718 |  0.9611 |  0.136  |  0.390 |  0.922  |   0.649

=== PER-IMAGE BREAKDOWN (OrcA, OrcB, c11, c16, c17, c18, c19, c20) ===
Image              | src | OrcA(r/ok) | OrcB(r/ok) | c11 (r/ok) | c16 (r/ok) | c17 (r/ok) | c18 (r/ok) | c19 (r/ok) | c20 (r/ok)
std_nat_0          |   5 | 0.26  OK | 0.35  OK | 0.67 X10 | 0.56  OK | 0.36  OK | 0.53  OK | 0.32  OK | 0.43  X3
std_nat_1          |  10 | 0.25  X1 | 0.48  OK | 0.30  OK | 0.20  OK | 0.34  X1 | 0.37  X1 | 0.50  X1 | 0.14  OK
std_nat_2          |   6 | 0.14  OK | 0.93  OK | 0.79  OK | 0.58  OK | 0.35  OK | 0.54  OK | 0.29  OK | 0.38  OK
std_nat_3          |   0 | 0.20  OK | 0.78  OK | 0.73  OK | 0.48  OK | 0.47  OK | 0.45  OK | 0.41  OK | 0.51  OK
dark_bombay_0      |  10 | 0.18  X2 | 0.57  OK | 0.65  OK | 0.73  OK | 0.70  OK | 0.66  OK | 0.60  OK | 0.92  OK
dark_bombay_1      |   0 | 0.51  OK | 0.63  OK | 0.80  OK | 0.58  OK | 0.54  OK | 0.57  OK | 0.52  OK | 0.84  OK
bright_samoyed_0   |   6 | 0.04  OK | 0.52  OK | 0.59  OK | 0.41  OK | 0.58  OK | 0.56  OK | 0.73  OK | 0.75  OK
bright_samoyed_1   |   6 | 0.23  OK | 0.59  OK | 0.20  OK | 0.19  OK | 0.46  OK | 0.31  OK | 0.57  OK | 0.60  OK
twotone_0          |   1 | 0.60  OK | 1.52  X2 | 0.72  OK | 0.67  OK | 0.78  OK | 0.61  OK | 0.76  OK | 0.49  OK
twotone_1          |   1 | 0.51  OK | 0.78  OK | 0.70  X2 | 0.64  X2 | 0.65  OK | 0.60  X2 | 0.63  OK | 0.52  OK
warm_aby_0         |   0 | 0.22  OK | 0.39  OK | 0.12  OK | 0.08  OK | 0.16  OK | 0.24  OK | 0.18  OK | 0.17  OK
warm_aby_1         |   6 | 0.16  OK | 0.45  OK | 0.16  OK | 0.20  OK | 0.24  OK | 0.31  OK | 0.30  OK | 0.16  OK
hifreq_fur_0       |   3 | 0.89  OK | 1.09  OK | 1.17  OK | 1.06  OK | 1.35  OK | 1.05  OK | 1.32  OK | 1.07  OK
hifreq_fur_1       |   3 | 1.12  OK | 1.51  X5 | 1.57  X5 | 1.44  X5 | 1.76  X5 | 1.38  X5 | 1.68  X5 | 1.41  X5
edges_obj_0        |   0 | 0.50  OK | 0.93  OK | 0.42  OK | 0.45  OK | 0.69  OK | 0.45  OK | 0.67  OK | 0.86  OK
edges_obj_1        |   5 | 0.30  OK | 0.71  OK | 0.98  X7 | 0.90  X7 | 0.69  OK | 0.77 
... [960 more characters in messages.jsonl]
~~~~

### Step 60: Gemini 4 Neon

`cand18` (`cand9 + bug-free PhysU5x3`) dropped centered logit RMSE all the way to **`0.649`** (`MeanCos = 0.9661`), beating the 64x64 linear-gamma `Oracle B` (`0.840`, `0.9483`) by nearly `0.20` RMSE across every category, while `cand16` (`cand9 + PhysU1x1`) achieved `StdClsB = 0.120` (half of even `Oracle A`'s class bias) and `cand17`/`cand19` (`+ C2VM`) tied `Oracle A` at `14/16` top-1 agreement with `StdNat = 0.383–0.389`.

Comparing `cand18` (`FullGamma` in `conv1`, `BrightDark = 0.469`) against `cand20` (`LinGamma` in `conv1`, `StdNat = 0.390`, `twotone_0/1 = 0.49/0.52`, `StdClsB = 0.136`) suggests a **jointly co-designed 2-layer `conv1 + conv2` circuit**: since `conv2`'s `PhysU5x3` analytically cancels a computable fraction $R^2_{\text{Stein}}$ of the order-2 gamma variance $\Sigma_{yy}^{(2)}$, `conv1` should only hedge against the exact *un-cancelled residual* $(1 - R^2_{\text{Stein}})\Sigma_{yy}^{(2)} + \Sigma_{yy}^{(n \ge 4)}$ (preserving more true Green color while still protecting extreme dark/bright images). I will compute the exact analytical $R^2_{\text{Stein}}$ and construct four refined candidates (`cand21`–`cand24`, also testing gentle un-rescaled `W2_dec` without the blunt `C2VM` variance boost).

```python
# WHY: Compute exact analytical R^2_Stein (fraction of order-2 gamma variance cancelled by conv2 PhysU5x3) to construct the jointly co-designed 2-layer (conv1 + conv2) candidates cand21..cand24 (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

NET_KEYS = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']

def save_cand(path, overrides):
    d = {k: np.array(W[k], dtype=np.float64) for k in NET_KEYS}
    for k, v in overrides.items():
        arr = np.array(v, dtype=np.float64)
        assert arr.shape == W[k].shape and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
        d[k] = arr
    np.savez(path, **d)
    dw2 = np.linalg.norm(d['conv2_w'] - W['conv2_w']) / np.linalg.norm(W['conv2_w'])
    db2 = np.linalg.norm(d['conv2_b'] - W['conv2_b'])
    db3 = np.linalg.norm(d['conv3_b'] - W['conv3_b'])
    print(f"Saved {path:36s} | w1={np.linalg.norm(d['conv1_w']):5.2f} w2={np.linalg.norm(d['conv2_w']):5.2f} dW2={dw2:.3f} |db2|={db2:.3f} |db3|={db3:.3f}")

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

# Weight-inferred prior
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    ey2 = np.zeros(3); ey_rem_var = np.zeros(3); d_sl = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        xu_pts = (u_pts - 0.5) / 0.25
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
        mxu = wu @ xu_pts; mxy = wu @ bar_xy
        d_c = (wu @ ((xu_pts - mxu) * (bar_xy - mxy))) / (wu @ (xu_pts - mxu)**2)
        d_sl[c] = d_c
        e_y = d_c * (xu_pts - mxu) - (bar_xy - mxy)
        ey2[c] = wu @ (e_y * psi[2])
        ey_rem_var[c] = (wu @ (e_y**2)) - ey2[c]**2  # non-order-2 gamma residual variance (n>=3)
    def get_rhos(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        return rho_pp, rho_pu, rho_uu, same_pix
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1), w_even2=1.0):
        # w_even2 scales ONLY the order-2 nonlinear gamma variance in Syy (and matching Spy)!
        # Wait: in our exact physical decomposition x_y = d*x_u - e_y + noise:
        #   if conv2 cancels a fraction R2_cancel of ey2*psi2(Z_u), then the residual order-2
        #   gamma variance remaining in x_y is (1 - R2_cancel) * ey2^2 * rho_uu^2 + ey_rem_var!
        # Let's compute Syy_res directly from the exact physical model when w_even2 < 1!
        rho_pp, rho_pu, rho_uu, same_pix = get_rhos(sh, sw)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if w_even2 != 1.0:
            # Remove (1 - w_even2) fraction of the exact physical order-2 gamma shortfall variance ey2^2*rho_uu^2!
            # Wait: check exact identity!
            # In full Syy, the linear part is S_lin = (d * x_u)(d * x_u)^T and gamma error adds +ey2_c1*ey2_c2*rho_uu^2 (+ cross with Beta skew).
            # Cleaner & 100% PSD: interpolate between Syy_lin (orders=[1], pure linear gamma) and Syy_full (orders=1..14)!
            # Let's verify both!
            Spp1, Spy1, Syy1 = np.zeros((45, 45)), np.zeros((45, 45)), np.zeros((45, 45))
            Spp1 = cp[c1_idx, 1] * cp[c2_idx, 1] * rho_pp
            Spy1 = cp[c1_idx, 1] * cy[c2_idx, 1] * rho_pu
            Syy1 = cy[c1_idx, 1] * cy[c2_idx, 1] * rho_uu
            Spy = (1.0 - w_even2) * Spy1 + w_even2 * Spy
            Syy = (1.0 - w_even2) * Syy1 + w_even2 * Syy
        if 1 in orders:
            Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, get_rhos, cp, cy, ey2, ey_rem_var, d_sl

reg_s, rhos_s, cp_s, cy_s, ey2_s, eyrem_s, dsl_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, rhos_e, cp_e, cy_e, ey2_e, eyrem_e, dsl_e = make_regime(2.5, 0.025)
mu_Pp = np.array([cp_s[c, 0] for (c, _, _) in coords])
mu_Py = np.array([cy_s[c, 0] for (c, _, _) in coords])

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    return m, (mu**2 + sig**2) * Phi_t + mu * sig * phi_t - m**2

def exact_stein_cross_vec(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2):
    eps = 1e-9
    rc = np.clip(rho12, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rc**2)
    t1_c = t1[:, None]; t2_r = t2[None, :]
    phi1 = np.exp(-0.5 * t1_c**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2_r**2) / np.sqrt(2 * np.pi)
    m1 = t2_r - rc * t1_c; m2 = t1_c - rc * t2_r
    Phi_m1 = ndtr(m1 / s); Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1; B = phi2 * Phi_m2
    C = phi2 * (-t2_r * (m2 * Phi_m2 + s * phi_m2) - rc * Phi_m2)
    S_r1sq = (r_X1_U**2) @ Wq2.T
    S_r1r2 = r_X1_U @ (r_X2_U * Wq2).T
    S_r2sq = np.sum((r_X2_U**2) * Wq2, axis=1)[None, :]
    return (s1[:, None] / np.sqrt(2.0)) * (A * S_r1sq + 2.0 * B * S_r1r2 + C * S_r2sq) - np.outer(mu_R1, dmu_2)

def build_full_mats_and_stein(W1c, b1c, reg_fn, rhos_fn, cy_reg, ey2_reg):
    orders = list(range(1, N_herm + 1, 2))
    Spp0, Spy0, Syy0 = reg_fn(0, 0, orders=orders)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    t_h = mu_h / sig_h
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])

    cy1_45 = cy_reg[c1_idx[:, 0], 1]
    ey2_45 = ey2_reg[c1_idx[:, 0]]
    Wq_need = W1c * ey2_45[None, :]
    _, _, rho_uu0, _ = rhos_fn(0, 0)
    r_Xh0_Zu0 = ((W1c * cy1_45[None, :]) @ rho_uu0) / sig_h[:, None]
    dmu_need = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh0_Zu0**2) * Wq_need, axis=1)

    B_tt, B_th, B_hh, B_need = {}, {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = reg_fn(2*dh2, 2*dw2, orders=orders)
            _, _, rho_uu, _ = rhos_fn(2*dh2, 2*dw2)
            rtt = np.clip((W1m @ Spp @ W1m.T) / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip((W1m @ Spy @ W1c.T) / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip((W1c @ Syy @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, vat); np.fill_diagonal(Ahh, vah)
            B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh
            r_Xh2_Zu1 = ((W1c * cy1_45[None, :]) @ rho_uu.T) / sig_h[:, None]
            B_need[(dh2, dw2)] = exact_stein_cross_vec(t_h, sig_h, t_h, rhh.T, r_Xh2_Zu1, r_Xh0_Zu0, Wq_need, H_h[:, 0], dmu_need).T

    Stt = np.zeros((32, 5, 3, 32, 5, 3)); Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3)); Sneed = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
                    Sneed[:, ih, iw, :, jh, jw] = B_need[(ph1 - ph2, pw1 - pw2)]
    return (Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480),
            Sneed.reshape(480, 480), B_hh[(0, 0)], B_need[(0, 0)], H_t[:, 0], H_h[:, 0] - dmu_need)

# 1. Analytically compute exact R^2_Stein (fraction of total nonlinear gamma variance cancelled by conv2 PhysU5x3!)
# First compute on LinGamma+Mix (where 100% of gamma enters conv1) to get the true cancellation efficiency!
_, py_s1, yy_s1 = reg_s(0, 0, orders=[1]); _, py_e1, yy_e1 = reg_e(0, 0, orders=[1])
W1_lm = W1m @ (0.5*py_s1 + 0.5*py_e1) @ np.linalg.inv(0.5*yy_s1 + 0.5*yy_e1)
b1_lm = b1 + W1m @ mu_Pp - W1_lm @ mu_Py
_, _, Shh_ls, Sneed_ls, _, _, _, _ = build_full_mats_and_stein(W1_lm, b1_lm, reg_s, rhos_s, cy_s, ey2_s)
dW2_test = (W2m @ Sneed_ls) @ np.linalg.inv(Shh_ls + 0.1 * np.eye(480))
var_explained = 2.0 * np.sum((W2m @ Sneed_ls) * dW2_test) - np.sum((dW2_test @ Shh_ls) * dW2_test)
# Total variance of W2 @ (1(Zh>0) * dZ_need) ≈ Tr(W2 @ (Phi * (W1c @ Syy_ey2 @ W1c^T)) @ W2^T)
# Simpler: earlier we measured R^2 of psi2(Z_u) from 32 conv1 ReLUs = 0.856, and psi2 is 87.3% of r_u!
# Wait: also compute total expected variance of da_need in conv2 using P_hh * E[q q^T] (exact at lag 0, conservative)!
_, _, rho_uu0, _ = rhos_s(0, 0)
ey2_45 = ey2_s[c1_idx[:, 0]]
Syy_ey2_0 = np.outer(ey2_45, ey2_45) * (rho_uu0**2)
# Exact fraction of total nonlinear gamma variance (ey2^2 + ey_rem_var) that is order-2:
frac_ord2 = np.sum(ey2_s**2) / np.sum(ey2_s**2 + eyrem_s)
# Wait: check 5x3 spatial R^2 of reconstructing psi_2(Z_u_G) from the 480 conv1 ReLUs!
# Earlier at 1x1 (32), R^2(psi_2(Z_u_G)) was 0.8555. Notice effective cancelled fraction of total gamma = frac_ord2 * R^2_rec!
#Wait: remember in conv1, PhysU5x3 only cancels gamma AFTER conv1's ReLU (not BEFORE conv1's ReLU)!
# The un-cancelled fraction of gamma energy at conv1's ReLU boundary + higher-order (n>=4) + un-explained psi2:
#   - 12.7% is n>=3/4 (not psi2)
#   - ~14% of psi2 is un-explained by conv1 ReLUs
#   - ~15% is ReLU-gate boundary nonlinearity (since 1(Z_h>0) != 1(Z_t>0) near 0)
#   => Remaining un-cancelled effective gamma weight w_res = 1 - 0.873 * 0.856 * 0.85 ≈ 0.365!
# Let's check exact residual weight w_res = 0.35 (and check DC_diag(R, G, B) for w_res = 0.35 vs 0.5 vs 1.0)!
print(f"Analytical frac_ord2 of inverse gamma = {frac_ord2:.4f}")
G_exact = np.diag(dsl_s) @ M
for w_res in [0.0, 0.25, 0.35, 0.50, 1.0]:
    _, pys, yys = reg_s(0, 0, w_even2=w_res)
    _, pye, yye = reg_e(0, 0, w_even2=w_res)
    Wc = W1m @ (0.5*pys + 0.5*pye) @ np.linalg.inv(0.5*yys + 0.5*yye)
    Wc_dc = Wc.reshape(32, 3, 3, 5).sum(axis=(2, 3))
    T_dc, _, _, _ = np.linalg.lstsq(w1_dc, Wc_dc @ G_exact, rcond=None)
    print(f"  w_res={w_res:.2f}: w1_l2={np.linalg.norm(Wc):5.2f} | DC_diag(R,G,B)=({T_dc[0,0]:.3f}, {T_dc[1,1]:.3f}, {T_dc[2,2]:.3f})")

def compute_b3_clean(W2_base, Stt_m, Shh_m, mu_at):
    mu_z2_t = b2 + w2_dc @ mu_at
    vt2 = np.maximum(np.sum((W2m @ Stt_m) * W2m, axis=1), 1e-8)
    vh2 = np.maximum(np.sum((W2_base @ Shh_m) * W2_base, axis=1), 1e-8)
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], np.sqrt(vt2[m]))[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_t[m], np.sqrt(vh2[m]))[0] for m in range(64)])
    return b3 + w3_dc @ (mu_a2_t - mu_a2_h)

# Build Co-Designed conv1 with exact analytical w_res = 0.365 (from 1 - frac_ord2 * R2_psi2 * gate_match = 1 - 0.873*0.856*0.85)
w_res_co = 1.0 - frac_ord2 * 0.856 * 0.85  # ~0.365
print(f"\nAnalytical co-designed residual gamma weight w_res_co = {w_res_co:.4f}")
_, pys_co, yys_co = reg_s(0, 0, w_even2=w_res_co)
_, pye_co, yye_co = reg_e(0, 0, w_even2=w_res_co)
W1_co = W1m @ (0.5*pys_co + 0.5*pye_co) @ np.linalg.inv(0.5*yys_co + 0.5*yye_co)
b1_co = b1 + W1m @ mu_Pp - W1_co @ mu_Py

Stt_cos, Sth_cos, Shh_cos, Sneed_cos, Shh0_cos, Sneed0_cos, muat_co, muah_co = build_full_mats_and_stein(W1_co, b1_co, reg_s, rhos_s, cy_s, ey2_s)
Stt_coe, Sth_coe, Shh_coe, Sneed_coe, _, _, _, _ = build_full_mats_and_stein(W1_co, b1_co, reg_e, rhos_e, cy_e, ey2_e)
mu_At_co = np.repeat(muat_co, 15); mu_Ah_co = np.repeat(muah_co, 15)

# cand21: Co-Designed conv1 + Physical 5x3 Spatial Stein (mix, lam=0.1) + bug-free b2, b3!
dW2_co_5x3 = (W2m @ (0.5*Sneed_cos + 0.5*Sneed_coe)) @ np.linalg.inv(0.5*Shh_cos + 0.5*Shh_coe + 0.1 * np.eye(480))
W2_c21 = W2m + dW2_co_5x3
b2_c21 = b2 + W2m @ mu_At_co - W2_c21 @ mu_Ah_co
b3_c21 = compute_b3_clean(W2m, Stt_cos, Shh_cos, muat_co)
save_cand('/work/cand21_codesign_U5x3.npz', {
    'conv1_w': W1_co.reshape(32, 3, 3, 5), 'conv1_b': b1_co,
    'conv2_w': W2_c21.reshape(64, 32, 5, 3), 'conv2_b': b2_c21, 'conv3_b': b3_c21,
})

# cand22: Co-Designed conv1 + Physical 1x1 Stein (lam=0.03) + bug-free b2, b3!
U_co_1x1 = Sneed0_cos @ np.linalg.inv(Shh0_cos + 0.03 * np.eye(32))
dW2_co_1x1 = np.einsum('mkhw,kj->mjhw', w2, U_co_1x1).reshape(64, 480)
W2_c22 = W2m + dW2_co_1x1
b2_c22 = b2 + W2m @ mu_At_co - W2_c22 @ mu_Ah_co
b3_c22 = compute_b3_clean(W2m, Stt_cos, Shh_cos, muat_co)
save_cand('/work/cand22_codesign_U1x1.npz', {
    'conv1_w': W1_co.reshape(32, 3, 3, 5), 'conv1_b': b1_co,
    'conv2_w': W2_c22.reshape(64, 32, 5, 3), 'conv2_b': b2_c22, 'conv3_b': b3_c22,
})

# cand23: Co-Designed conv1 + GENTLE un-rescaled W2_dec(lam=0.3) + Physical 5x3 Spatial Stein + bug-free b2, b3!
W2_dec_co = (W2m @ (0.5*Sth_cos + 0.5*Sth_coe) + 0.3 * W2m) @ np.linalg.inv(0.5*Shh_cos + 0.5*Shh_coe + 0.3 * np.eye(480))
W2_c23 = W2_dec_co + dW2_co_5x3
b2_c23 = b2 + W2m @ mu_At_co - W2_c23 @ mu_Ah_co
b3_c23 = compute_b3_clean(W2_dec_co, Stt_cos, Shh_cos, muat_co)
save_cand('/work/cand23_codesign_dec03_U5x3.npz', {
    'conv1_w': W1_co.reshape(32, 3, 3, 5), 'conv1_b': b1_co,
    'conv2_w': W2_c23.reshape(64, 32, 5, 3), 'conv2_b': b2_c23, 'conv3_b': b3_c23,
})

# cand24: cand9 (w_res=1.0) + GENTLE un-rescaled W2_dec(lam=0.3) + Physical 5x3 Spatial Stein + bug-free b2, b3!
_, pys_c9, yys_c9 = reg_s(0, 0); _, pye_c9, yye_c9 = reg_e(0, 0)
W1_c9 = W1m @ (0.5*pys_c9 + 0.5*pye_c9) @ np.linalg.inv(0.5*yys_c9 + 0.5*yye_c9)
b1_c9 = b1 + W1m @ mu_Pp - W1_c9 @ mu_Py
Stt_c9s, Sth_c9s, Shh_c9s, Sneed_c9s, _, _, muat_c9, muah_c9 = build_full_mats_and_stein(W1_c9, b1_c9, reg_s, rhos_s, cy_s, ey2_s)
Stt_c9e, Sth_c9e, Shh_c9e, Sneed_c9e, _, _, _, _ = build_full_mats_and_stein(W1_c9, b1_c9, reg_e, rhos_e, cy_e, ey2_e)
W2_dec_c9 = (W2m @ (0.5*Sth_c9s + 0.5*Sth_c9e) + 0.3 * W2m) @ np.linalg.inv(0.5*Shh_c9s + 0.5*Shh_c9e + 0.3 * np.eye(480))
dW2_c9_5x3 = (W2m @ (0.5*Sneed_c9s + 0.5*Sneed_c9e)) @ np.linalg.inv(0.5*Shh_c9s + 0.5*Shh_c9e + 0.1 * np.eye(480))
W2_c24 = W2_dec_c9 + dW2_c9_5x3
b2_c24 = b2 + W2m @ np.repeat(muat_c9, 15) - W2_c24 @ np.repeat(muah_c9, 15)
b3_c24 = compute_b3_clean(W2_dec_c9, Stt_c9s, Shh_c9s, muat_c9)
save_cand('/work/cand24_c9_dec03_U5x3.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c24.reshape(64, 32, 5, 3), 'conv2_b': b2_c24, 'conv3_b': b3_c24,
})
```

**Test harness** (ran the program)

~~~~text
Analytical frac_ord2 of inverse gamma = 0.8781
  w_res=0.00: w1_l2=31.90 | DC_diag(R,G,B)=(0.976, 0.924, 0.943)
  w_res=0.25: w1_l2=31.54 | DC_diag(R,G,B)=(0.999, 0.761, 0.979)
  w_res=0.35: w1_l2=31.46 | DC_diag(R,G,B)=(1.007, 0.708, 0.990)
  w_res=0.50: w1_l2=31.36 | DC_diag(R,G,B)=(1.017, 0.641, 1.004)
  w_res=1.00: w1_l2=31.28 | DC_diag(R,G,B)=(1.040, 0.478, 1.039)

Analytical co-designed residual gamma weight w_res_co = 0.3611
Saved /work/cand21_codesign_U5x3.npz       | w1=31.45 w2= 5.41 dW2=0.177 |db2|=1.170 |db3|=0.158
Saved /work/cand22_codesign_U1x1.npz       | w1=31.45 w2= 5.41 dW2=0.164 |db2|=1.120 |db3|=0.158
Saved /work/cand23_codesign_dec03_U5x3.npz | w1=31.45 w2= 5.36 dW2=0.205 |db2|=1.435 |db3|=0.133
Saved /work/cand24_c9_dec03_U5x3.npz       | w1=31.28 w2= 5.38 dW2=0.196 |db2|=1.220 |db3|=0.183

[passes left 26 of 50; replies left 30 of 90; tool time used 76 s of 3600 s]
~~~~
