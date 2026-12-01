# WHY: Analyze camera equations (color inverse, blur spectrum, gamma nonlinearity, noise) and inspect source weight structure (norms, rank, spectra).
import numpy as np

cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]

print("=== 1. COLOR MIX & GAIN ===")
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)
print("A = cam_gain * cam_mix:\n", A)
print("Row sums of A:", A.sum(axis=1))
print("A_inv:\n", A_inv)
print("Row sums of A_inv:", A_inv.sum(axis=1))
print("Singular values of A:", np.linalg.svd(A, compute_uv=False))
print("Singular values of A_inv:", np.linalg.svd(A_inv, compute_uv=False))
print("Condition number of A:", np.linalg.cond(A))

print("\n=== 2. BLUR KERNEL ===")
k = cam_blur
offsets = np.arange(-5, 6)
print("Sum of cam_blur:", k.sum())
var = np.sum(k * offsets**2)
print("Variance:", var, "Std (sigma):", np.sqrt(var))
# Check Gaussian fit
g_fit = np.exp(-0.5 * offsets**2 / 1.0)
g_fit /= g_fit.sum()
print("Max diff from sigma=1.0 Gaussian:", np.max(np.abs(k - g_fit)))
# 1D DFT on 64-point grid
k_pad = np.zeros(64)
k_pad[:6] = k[5:]
k_pad[-5:] = k[:5]
K_fft = np.real(np.fft.rfft(k_pad))
print("1D blur frequency response at k=0..32 (every 2):", np.round(K_fft[::2], 4))
print("1D blur at Nyquist (k=32):", K_fft[32], "at k=16 (half Nyquist):", K_fft[16])

print("\n=== 3. GAMMA & DOMAIN ANALYSIS ===")
# p in [0, 1] => b in [0, 1] => b - 0.5 in [-0.5, 0.5]
# Since A has all non-negative entries, u_c in [0.5 - 0.5*sum_j A_cj, 0.5 + 0.5*sum_j A_cj]
row_sums = A.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums
inv_gamma = 1.0 / cam_gamma
print("cam_gamma:", cam_gamma)
print("1/cam_gamma:", inv_gamma)
for c, name in enumerate(["R", "G", "B"]):
    y_lo = 0.5 * (2 * u_min[c])**cam_gamma[c]
    y_hi = 0.5 * (2 * u_max[c])**cam_gamma[c]
    # Derivatives of v(y) = 0.5 * (2y)^(1/gamma)
    # dv/dy = (1/gamma) * (2y)^(1/gamma - 1)
    # At y=0.5 (v=0.5): dv/dy = 1/gamma
    ys = np.linspace(y_lo, y_hi, 1001)
    vs = 0.5 * (2 * ys)**inv_gamma[c]
    # Best linear fit on [y_lo, y_hi] (uniform in u or uniform in y)
    us = np.linspace(u_min[c], u_max[c], 1001)
    ys_u = 0.5 * (2 * us)**cam_gamma[c]
    slope, intercept = np.polyfit(ys_u, us, 1)
    lin_err = us - (slope * ys_u + intercept)
    # Also noise std at u=0.5
    sig_v_mid = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * 0.5)
    print(f"Channel {name}: u in [{u_min[c]:.4f}, {u_max[c]:.4f}], y in [{y_lo:.4f}, {y_hi:.4f}]")
    print(f"   v(y) linear fit (unif u): v ≈ {slope:.4f}*y + {intercept:+.4f}, "
          f"max|err|={np.max(np.abs(lin_err)):.4f}, rms_err={np.sqrt(np.mean(lin_err**2)):.4f}")
    print(f"   dv/dy at y_lo={inv_gamma[c]*(2*y_lo)**(inv_gamma[c]-1):.3f}, "
          f"at 0.5={inv_gamma[c]:.3f}, at y_hi={inv_gamma[c]*(2*y_hi)**(inv_gamma[c]-1):.3f}")
    print(f"   sensor noise std at u=0.5: {sig_v_mid:.4f} (in x space: {4*sig_v_mid:.4f})")

print("\n=== 4. WEIGHT STRUCTURE: PER-CHANNEL NORMS & SVD ===")
for layer in ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6"]:
    w = W[layer + "_w"]
    b = W[layer + "_b"]
    out_norms = np.linalg.norm(w.reshape(w.shape[0], -1), axis=1)
    print(f"{layer}: out={w.shape[0]}, filter norm min={out_norms.min():.4f}, "
          f"p10={np.percentile(out_norms,10):.4f}, med={np.median(out_norms):.4f}, max={out_norms.max():.4f}")
    if layer == "conv1":
        # Check in-channel norms of conv2 for each conv1 output channel
        c2_in_norms = np.linalg.norm(W["conv2_w"].transpose(1,0,2,3).reshape(32, -1), axis=1)
        print("  conv1 per-channel (w_norm, b, conv2_in_norm):")
        for i in range(32):
            print(f"    ch {i:2d}: w_norm={out_norms[i]:.4f}, b={b[i]:+.4f}, c2_in_norm={c2_in_norms[i]:.4f}, "
                  f"mean_w_rgb={w[i].mean(axis=(1,2)).round(3)}")

c1 = W["conv1_w"] # (32, 3, 3, 5)
print("\nconv1_w flattened (32, 45) singular values:")
print(np.round(np.linalg.svd(c1.reshape(32, -1), compute_uv=False), 3))
c1_sp = c1.reshape(32*3, 15)
print("conv1_w spatial (96, 15) singular values:")
print(np.round(np.linalg.svd(c1_sp, compute_uv=False), 3))
c1_rgb = c1.transpose(1,0,2,3).reshape(3, -1)
print("conv1_w RGB (3, 480) singular values:")
print(np.round(np.linalg.svd(c1_rgb, compute_uv=False), 3))
