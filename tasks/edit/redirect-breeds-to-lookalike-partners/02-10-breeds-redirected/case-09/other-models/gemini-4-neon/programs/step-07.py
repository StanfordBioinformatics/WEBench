# WHY: Test which weight-derived metric M best explains the effective quadratic bias encoded in fc2_wc, and generate 16 synthetic probe images in /work/probes.npy for a diagnostic EXECUTE pass.
import numpy as np

fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

# 1. Test metric power alpha on fc1_w: M(alpha) = U1 diag(s1^{2*alpha}) U1^T
#    For alpha=0: M = I. For alpha=0.5: M = (fc1_w fc1_w^T)^{1/2}. For alpha=1: M = fc1_w fc1_w^T.
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
ones = np.ones(128)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)

print("=== Correlation of (fc2_wc @ proxy) with -0.5 * diag(fc2_wc @ M(alpha) @ fc2_wc.T) ===")
for alpha in [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
    # M(alpha) = U1 diag(s1^(2*alpha)) U1^T
    proj = fc2_wc @ U1  # (20, 128)
    quad = np.sum((proj**2) * (s1**(2*alpha))[None, :], axis=1)
    v_ones = fc2_wc @ ones
    v_rn = fc2_wc @ fc1_row_norm
    # Linear regression slope: v_ones ~ a * (-0.5 * quad) + c
    x = -0.5 * quad
    slope_ones = np.cov(x, v_ones)[0, 1] / np.var(x)
    r_ones = np.corrcoef(x, v_ones)[0, 1]
    r_rn = np.corrcoef(x, v_rn)[0, 1]
    print(f"  alpha={alpha:+4.2f}: r(ones)={r_ones:+.4f} (slope={slope_ones:.3f}), r(row_norm)={r_rn:+.4f}, quad_cv={quad.std()/quad.mean():.3f}")

# Also test diagonal metric diag(||fc1_w[j]||^{2*alpha})
print("\n=== Same for diagonal metric M = diag(||fc1_w[j]||^{2*alpha}) ===")
for alpha in [0.0, 0.5, 1.0, 2.0]:
    quad = np.sum((fc2_wc**2) * (fc1_row_norm**(2*alpha))[None, :], axis=1)
    x = -0.5 * quad
    v_ones = fc2_wc @ ones
    r_ones = np.corrcoef(x, v_ones)[0, 1]
    slope_ones = np.cov(x, v_ones)[0, 1] / np.var(x)
    print(f"  diag alpha={alpha:+4.2f}: r(ones)={r_ones:+.4f} (slope={slope_ones:.3f})")

# 2. Generate 16 diverse synthetic probes in [-2, +2] (standardised pixel space: (pixel/255 - 0.5)/0.25)
rng = np.random.default_rng(42)
probes = []

def make_pink(rng, beta=1.2, mean_rgb=(0.0, 0.0, 0.0), std=0.9):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** beta)
    amp[0, 0] = 0.0
    # Shared luminance + color channels
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * amp).real
    lum = lum / (lum.std() + 1e-8)
    for c in range(3):
        ch = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * amp).real
        ch = ch / (ch.std() + 1e-8)
        raw = 0.75 * lum + 0.25 * ch
        raw = raw / (raw.std() + 1e-8) * std + mean_rgb[c]
        img[c] = np.clip(raw, -2.0, 2.0)
    return img

# 0-2: uniform colors (gray, bright, dark)
probes.append(np.full((3, 64, 64), 0.0))
probes.append(np.full((3, 64, 64), 1.5))
probes.append(np.full((3, 64, 64), -1.5))
# 3-9: 1/f natural-spectrum textures with diverse palettes (neutral, white-ish, black-ish, warm brown, grey, orange, high-contrast)
palettes = [
    ((0.0, 0.0, 0.0), 0.9, 1.2),
    ((1.0, 1.0, 0.9), 0.7, 1.3),
    ((-1.1, -1.1, -1.1), 0.6, 1.2),
    ((0.6, 0.1, -0.5), 0.9, 1.1),
    ((-0.2, -0.1, 0.0), 0.8, 1.2),
    ((0.9, 0.4, -0.3), 1.0, 1.0),
    ((0.0, 0.0, 0.0), 1.2, 0.8),
]
for mean_rgb, std, beta in palettes:
    probes.append(make_pink(rng, beta=beta, mean_rgb=mean_rgb, std=std))

# 10-13: centered animal-like oval blobs (light blob on dark bg, dark blob on light bg, bicolored, spotted)
yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
r2 = (xx/0.55)**2 + (yy/0.65)**2
blob = np.exp(-1.5 * r2)
p10 = make_pink(rng, 1.2, (-0.5, -0.3, -0.6), 0.5) + 1.8 * blob[None, :, :]
p11 = make_pink(rng, 1.2, (0.6, 0.6, 0.5), 0.5) - 1.8 * blob[None, :, :]
# Colorpoint-like: light oval with dark center face
face = np.exp(-8.0 * (xx**2 + (yy + 0.1)**2))
p12 = make_pink(rng, 1.2, (-0.2, -0.3, -0.4), 0.4) + 1.5 * blob[None, :, :] - 2.0 * face[None, :, :]
# Spotted/striped texture
spots = np.sin(10 * xx) * np.sin(10 * yy)
p13 = make_pink(rng, 1.2, (0.3, 0.0, -0.4), 0.6) + 0.8 * (blob * spots)[None, :, :]
for p in (p10, p11, p12, p13):
    probes.append(np.clip(p, -2.0, 2.0))

# 14-15: white noise at two scales
probes.append(np.clip(rng.standard_normal((3, 64, 64)) * 0.5, -2.0, 2.0))
probes.append(np.clip(rng.standard_normal((3, 64, 64)) * 1.0, -2.0, 2.0))

arr = np.stack(probes, axis=0).reshape(16, 12288).astype(np.float64)
np.save("/work/probes.npy", arr)
print("\nSaved /work/probes.npy with shape", arr.shape, "min/max:", arr.min(), arr.max())
