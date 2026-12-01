# WHY: Further analyze fc2/fc1 weight structure and build 16 diverse probe inputs for a diagnostic EXECUTE measurement of feature scales.
import numpy as np

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

# Check exact linear fit between ||w_c||_I^2, ||w_c||_S^2 and W2_c @ 1
n2_I = (W2_c**2).sum(axis=1)
n2_S = ((W2_c @ W1)**2).sum(axis=1)
z_ones = W2_c @ np.ones(128)
# slope of z_ones against -0.5 * n2_I and -0.5 * n2_S
for name, x in [("-0.5 * ||w_c||_I^2", -0.5 * n2_I), ("-0.5 * ||w_c||_S^2", -0.5 * n2_S)]:
    xc = x - x.mean()
    yc = z_ones - z_ones.mean()
    slope = (xc @ yc) / (xc @ xc)
    r = np.corrcoef(x, z_ones)[0, 1]
    print(f"z_ones vs {name:20s}: r={r:+.4f}, slope={slope:.4f}")

# Check diagonal of W1 @ W1.T vs row norms, and check non-negativity structure of W1
S_W1 = W1 @ W1.T
off_diag = S_W1 - np.diag(np.diag(S_W1))
print(f"\nW1 @ W1^T: diag mean={np.diag(S_W1).mean():.4f} std={np.diag(S_W1).std():.4f}, "
      f"off-diag rms={np.sqrt((off_diag**2).mean()):.4f}, max_abs_off={np.abs(off_diag).max():.4f}")

# Check singular value decay of W1 @ W1.T
eig_S = np.linalg.eigvalsh(S_W1)[::-1]
print("Top 15 eigenvalues of W1 @ W1^T:", np.round(eig_S[:15], 3))
print("Sum of top 10 / total trace:", round(float(eig_S[:10].sum() / eig_S.sum()), 4))
print("Sum of top 20 / total trace:", round(float(eig_S[:20].sum() / eig_S.sum()), 4))

# Build 16 probe inputs [16, 3, 64, 64] in standardized pixel space [-2, 2]
rng = np.random.default_rng(42)

def pink_2d(shape, alpha=1.5):
    H, W_ = shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha)
    amp[0, 0] = 0.0
    phase = rng.uniform(0, 2*np.pi, size=(H, W_))
    spec = amp * np.exp(1j * phase)
    img = np.fft.ifft2(spec).real
    img = (img - img.mean()) / (img.std() + 1e-12)
    return img

def make_pink_rgb(mean_rgb, std_lum=0.75, std_chr=0.25, alpha=1.3):
    lum = pink_2d((64, 64), alpha=alpha) * std_lum
    c1 = pink_2d((64, 64), alpha=alpha) * std_chr
    c2 = pink_2d((64, 64), alpha=alpha) * std_chr
    # RGB correlated via lum + chroma
    r = mean_rgb[0] + lum + 0.7 * c1 + 0.3 * c2
    g = mean_rgb[1] + lum - 0.3 * c1 - 0.3 * c2
    b = mean_rgb[2] + lum - 0.4 * c1 + 0.7 * c2
    return np.clip(np.stack([r, g, b], axis=0), -2.0, 2.0)

probes = []
# 0-3: uniform color patches (gray, dark, light, warm brown)
probes.append(np.zeros((3, 64, 64)))
probes.append(np.full((3, 64, 64), -1.5))
probes.append(np.full((3, 64, 64), +1.5))
probes.append(np.array([0.6, 0.0, -0.8])[:, None, None] * np.ones((1, 64, 64)))

# 4-11: 8 neutral-mean / varied-palette natural-spectrum 1/f^alpha textures
palettes = [
    ([0.0, 0.0, 0.0], 0.8, 0.25, 1.3),
    ([0.0, 0.0, 0.0], 0.8, 0.25, 1.0),
    ([0.0, 0.0, 0.0], 0.8, 0.25, 1.6),
    ([0.0, 0.0, 0.0], 0.5, 0.15, 1.3),
    ([0.3, 0.1, -0.2], 0.7, 0.3, 1.3),
    ([-0.4, -0.3, -0.2], 0.7, 0.2, 1.3),
    ([0.5, 0.5, 0.5], 0.6, 0.2, 1.3),
    ([0.1, 0.3, -0.3], 0.8, 0.3, 1.2),
]
for mrgb, sl, sc, al in palettes:
    probes.append(make_pink_rgb(mrgb, sl, sc, al))

# 12-15: 4 centered furry-textured blobs (white, black, ginger/brown, gray) on natural background
yy, xx = np.mgrid[0:64, 0:64]
mask = np.exp(-(((yy - 32.0)/16.0)**2 + ((xx - 32.0)/14.0)**2))
mask = np.clip((mask - 0.3) * 3.0, 0.0, 1.0)[None, :, :]
fg_colors = [
    [1.3, 1.3, 1.3],     # white furry blob
    [-1.4, -1.4, -1.4],  # black furry blob
    [0.8, 0.1, -0.6],    # ginger/brown blob
    [0.0, 0.0, 0.0],     # gray tabby-like blob
]
for fg_c in fg_colors:
    bg = make_pink_rgb([-0.1, 0.2, -0.2], 0.6, 0.25, 1.4)
    fg = make_pink_rgb(fg_c, 0.4, 0.15, 0.8)  # finer fur-like texture
    img = np.clip(mask * fg + (1.0 - mask) * bg, -2.0, 2.0)
    probes.append(img)

probes = np.array(probes, dtype=np.float32)
np.save("/work/probes.npy", probes)
print("Saved /work/probes.npy with shape:", probes.shape, "dtype:", probes.dtype, "min/max:", probes.min(), probes.max())
