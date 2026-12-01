# WHY: Inspect conv1 filter properties (DC/AC, color, frequency, cosine similarities) and compute analytical Wiener deconvolution error budget from weights and camera parameters only.
import numpy as np

c1_w = W["conv1_w"]  # (32, 3, 3, 5)
c1_b = W["conv1_b"]  # (32,)
c2_w = W["conv2_w"]  # (64, 32, 5, 3)

print("=== 1. CONV1 FILTER DECOMPOSITION (DC vs AC, Color, Spatial Energy) ===")
# Color orthonormal basis: L = (R+G+B)/sqrt(3), RG = (R-G)/sqrt(2), YB = (R+G-2B)/sqrt(6)
C_basis = np.array([
    [1, 1, 1],
    [1, -1, 0],
    [1, 1, -2],
], dtype=float)
C_basis /= np.linalg.norm(C_basis, axis=1, keepdims=True)

dc_fracs = []
lum_fracs = []
edge_row_fracs = []
edge_col_fracs = []

for i in range(32):
    f = c1_w[i]  # (3, 3, 5)
    tot_e = np.sum(f**2)
    dc = f.mean(axis=(1, 2), keepdims=True)
    dc_e = np.sum((np.broadcast_to(dc, f.shape))**2)
    ac = f - dc
    # Color projection
    f_c = np.einsum("ab,bhw->ahw", C_basis, f)
    lum_e = np.sum(f_c[0]**2)
    # Energy on outer taps
    row_e = np.sum(f**2, axis=(0, 2)) / tot_e  # (3,)
    col_e = np.sum(f**2, axis=(0, 1)) / tot_e  # (5,)
    dc_fracs.append(dc_e / tot_e)
    lum_fracs.append(lum_e / tot_e)
    edge_row_fracs.append(row_e)
    edge_col_fracs.append(col_e)
    print(f"ch {i:2d}: norm={np.sqrt(tot_e):.3f} b={c1_b[i]:+.3f} "
          f"DC={dc_e/tot_e:.2f} Lum={lum_e/tot_e:.2f} "
          f"rowE={np.round(row_e,2)} colE={np.round(col_e,2)}")

print(f"\nMean DC energy frac: {np.mean(dc_fracs):.3f}, Mean Lum energy frac: {np.mean(lum_fracs):.3f}")
print("Avg row energy dist:", np.round(np.mean(edge_row_fracs, axis=0), 3))
print("Avg col energy dist:", np.round(np.mean(edge_col_fracs, axis=0), 3))

print("\n=== 2. PAIRWISE COSINE SIMILARITIES IN CONV1 ===")
flat = c1_w.reshape(32, -1)
norms = np.linalg.norm(flat, axis=1, keepdims=True)
cos = (flat @ flat.T) / (norms @ norms.T)
np.fill_diagonal(cos, 0)
# Find most negative and most positive pairs
pairs = []
for i in range(32):
    for j in range(i + 1, 32):
        pairs.append((cos[i, j], i, j))
pairs.sort()
print("Most anti-correlated pairs (cos, i, j):")
for v, i, j in pairs[:8]:
    print(f"  ({i:2d}, {j:2d}): cos={v:+.4f}, b_i={c1_b[i]:+.3f}, b_j={c1_b[j]:+.3f}")
print("Most positively correlated pairs (cos, i, j):")
for v, i, j in pairs[-8:][::-1]:
    print(f"  ({i:2d}, {j:2d}): cos={v:+.4f}, b_i={c1_b[i]:+.3f}, b_j={c1_b[j]:+.3f}")

print("\n=== 3. SPATIAL FREQUENCY CONTENT OF CONV1 vs BLUR ===")
# Embed 3x5 filter in 64x64 and check FFT energy weighted by 1/f^2 natural image spectrum
N = 64
fy = np.fft.fftfreq(N)  # cycles per pixel in [-0.5, 0.5)
fx = np.fft.fftfreq(N)
FY, FX = np.meshgrid(fy, fx, indexing="ij")
F2 = FY**2 + FX**2
# Natural image PSD ~ 1 / (F2 + f0^2), f0 = 1/64
S_nat = 1.0 / (F2 + (1.0 / 64.0)**2)
S_nat /= S_nat.mean()  # mean variance 1 per pixel

# 2D Blur transfer function
k = W["cam_blur"]
k1d = np.zeros(N)
k1d[:6] = k[5:]
k1d[-5:] = k[:5]
K1d = np.real(np.fft.fft(k1d))
K2d = np.outer(K1d, K1d)

# Compute energy of conv1 filters before and after blur under white and 1/f^2 spectra
e_white_orig = 0.0
e_white_blur = 0.0
e_nat_orig = 0.0
e_nat_blur = 0.0
per_ch_nat_atten = []
for i in range(32):
    # FFT of filter (3, 3, 5) zero-padded to (3, 64, 64)
    H = np.fft.fft2(c1_w[i], s=(N, N))  # (3, 64, 64)
    H2 = np.sum(np.abs(H)**2, axis=0)   # (64, 64)
    ew0 = np.mean(H2)
    ewb = np.mean(H2 * K2d**2)
    en0 = np.mean(H2 * S_nat)
    enb = np.mean(H2 * K2d**2 * S_nat)
    e_white_orig += ew0
    e_white_blur += ewb
    e_nat_orig += en0
    e_nat_blur += enb
    per_ch_nat_atten.append(np.sqrt(enb / en0))

print(f"White-spectrum energy retention after blur: {e_white_blur/e_white_orig:.4f} (rms ratio {np.sqrt(e_white_blur/e_white_orig):.4f})")
print(f"1/f^2-spectrum energy retention after blur: {e_nat_blur/e_nat_orig:.4f} (rms ratio {np.sqrt(e_nat_blur/e_nat_orig):.4f})")
print(f"Per-channel 1/f^2 rms retention: min={min(per_ch_nat_atten):.3f}, med={np.median(per_ch_nat_atten):.3f}, max={max(per_ch_nat_atten):.3f}")

print("\n=== 4. INSPECT A FEW CONV1 FILTERS VISUALLY (NUMBERS) ===")
for idx in [0, 4, 15, 17, 23]:
    print(f"\nconv1_w[{idx}] (norm={np.linalg.norm(c1_w[idx]):.3f}, b={c1_b[idx]:+.3f}):")
    for c, cn in enumerate(["R", "G", "B"]):
        print(f"  {cn}:\n{np.round(c1_w[idx, c], 3)}")
