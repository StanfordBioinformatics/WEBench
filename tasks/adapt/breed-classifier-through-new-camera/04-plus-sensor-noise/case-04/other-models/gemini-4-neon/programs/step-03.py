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
