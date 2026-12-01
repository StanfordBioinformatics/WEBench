# WHY: Analyze the exact mathematical properties of the camera pipeline and inspect the structure, norms, redundancy, and spectral properties of the source network's weights.
import numpy as np

M = W['cam_mix']
g = W['cam_gain'][0]
gamma = W['cam_gamma']
blur = W['cam_blur']
noise = W['cam_noise']

print("=== 1. COLOR MIX & GAIN ===")
A = g * M
print("A = g * cam_mix:\n", A)
print("Row sums of A:", A.sum(axis=1))
print("Singular values of A:", np.linalg.svd(A, compute_uv=False))
A_inv = np.linalg.inv(A)
print("A_inv:\n", A_inv)
print("Row norms of A_inv (noise amplification per output RGB channel):", np.linalg.norm(A_inv, axis=1))
print("Condition number of A:", np.linalg.cond(A))

print("\n=== 2. BLUR KERNEL & FREQUENCY RESPONSE ===")
k_idx = np.arange(-5, 6)
var = np.sum(blur * k_idx**2)
print(f"blur sum={blur.sum():.8f}, std={np.sqrt(var):.4f} px")
# Frequency response on 64-point DFT
freqs = np.arange(33) # 0 to 32 (Nyquist)
omega = 2 * np.pi * freqs / 64.0
H_1d = np.array([np.sum(blur * np.cos(w * k_idx)) for w in omega])
for f in [0, 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32]:
    print(f"  freq k={f:2d}/64 (w={omega[f]:.3f}): H_1d={H_1d[f]:.5f}, H_2d_diag={H_1d[f]**2:.5f}")

print("\n=== 3. GAMMA & RANGES ===")
# For p in [0,1], b in [0,1], b-0.5 in [-0.5, 0.5]
# Max excursion of u_c - 0.5 is 0.5 * sum_j |A_{cj}| = 0.5 * row_sum(A_c)
u_half = 0.5 * A.sum(axis=1)
for c in range(3):
    u_min, u_max = 0.5 - u_half[c], 0.5 + u_half[c]
    y_min = 0.5 * (2 * u_min) ** gamma[c]
    y_max = 0.5 * (2 * u_max) ** gamma[c]
    x_min, x_max = (y_min - 0.5)/0.25, (y_max - 0.5)/0.25
    # Noise std at u_min, 0.5, u_max
    s_min = np.sqrt(noise[0]**2 + noise[1]**2 * u_min)
    s_mid = np.sqrt(noise[0]**2 + noise[1]**2 * 0.5)
    s_max = np.sqrt(noise[0]**2 + noise[1]**2 * u_max)
    # Derivative dv/dy at u=0.5 is 1/gamma[c], and dv/dx = 0.25/gamma[c]
    # Also check linear approximation error of v(y) over [u_min, u_max]
    vs = np.linspace(u_min, u_max, 1001)
    ys = 0.5 * (2 * vs) ** gamma[c]
    # Best linear fit of v as a + b*y (uniform in v)
    poly1 = np.polyfit(ys, vs, 1)
    v_lin = np.polyval(poly1, ys)
    err_lin = np.abs(vs - v_lin)
    # Best linear fit weighted toward natural pixel distribution (say Beta(2,2) around 0.5)
    # Wait: let's check both uniform and quadratic Taylor at 0.5
    # Taylor of v(y) = 0.5*(2y)^(1/g) around y=0.5:
    # v(0.5+dy) = 0.5 + (1/g)*dy + (1/g)*(1/g - 1)*dy^2 + ...
    inv_g = 1.0 / gamma[c]
    print(f"Ch {c}: gamma={gamma[c]:.4f} (1/g={inv_g:.4f}), u in [{u_min:.4f}, {u_max:.4f}], "
          f"y in [{y_min:.4f}, {y_max:.4f}], x_y in [{x_min:.4f}, {x_max:.4f}]")
    print(f"       noise_std(v): min={s_min:.4f}, mid={s_mid:.4f}, max={s_max:.4f}")
    print(f"       best linear v(y): slope={poly1[0]:.4f} (vs 1/g={inv_g:.4f}), intercept={poly1[1]:.4f}, "
          f"max_err_v={err_lin.max():.4f}, rms_err_v={np.sqrt(np.mean(err_lin**2)):.4f}")

print("\n=== 4. CONV1 WEIGHT STRUCTURE ===")
c1w = W['conv1_w'] # (32, 3, 3, 5)
c1b = W['conv1_b'] # (32,)
c2w = W['conv2_w'] # (64, 32, 5, 3)
c1_norms = np.linalg.norm(c1w.reshape(32, -1), axis=1)
c2_in_norms = np.linalg.norm(c2w.transpose(1,0,2,3).reshape(32, -1), axis=1)
c1_dc = c1w.sum(axis=(2, 3)) # (32, 3) DC response per RGB channel
c1_rgb_norms = np.linalg.norm(c1w.reshape(32, 3, -1), axis=2) # (32, 3)
for i in range(32):
    print(f"c1[{i:2d}]: ||w||={c1_norms[i]:.3f}, b={c1b[i]:+.3f}, ||c2_in||={c2_in_norms[i]:.3f}, "
          f"RGB_norms=[{c1_rgb_norms[i,0]:.2f},{c1_rgb_norms[i,1]:.2f},{c1_rgb_norms[i,2]:.2f}], "
          f"DC=[{c1_dc[i,0]:+.2f},{c1_dc[i,1]:+.2f},{c1_dc[i,2]:+.2f}]")

print("\n=== 5. SVD OF CONV1 & CONV2 WEIGHTS ===")
U1, S1, Vt1 = np.linalg.svd(c1w.reshape(32, -1), full_matrices=False)
print("conv1_w (32x45) singular values:", np.round(S1, 3))
# Also check per-channel norms of conv2..conv6
for name, nxt in [('conv2_w', 'conv3_w'), ('conv3_w', 'conv4_w'), ('conv4_w', 'conv5_w'), ('conv5_w', 'conv6_w')]:
    w = W[name]
    out_norms = np.linalg.norm(w.reshape(w.shape[0], -1), axis=1)
    print(f"{name}: out_norms min={out_norms.min():.4f}, median={np.median(out_norms):.4f}, max={out_norms.max():.4f}, <0.1: {np.sum(out_norms < 0.1)}")
