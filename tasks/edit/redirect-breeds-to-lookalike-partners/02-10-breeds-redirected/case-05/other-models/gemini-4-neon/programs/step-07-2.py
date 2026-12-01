# WHY: Generate 16 diverse natural-spectrum and color/texture probe images in [-2, 2] to measure activation scales, sparsity, and feature/logit statistics via EXECUTE.
import numpy as np

rng = np.random.default_rng(42)

def make_pink_image(rng, color_mean, color_cov_sqrt, beta=1.5):
    # 2D 1/f^beta spectrum per channel, correlated across RGB
    H, W = 64, 64
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** beta)
    amp[0, 0] = 0.0
    chans = []
    for _ in range(3):
        noise = rng.standard_normal((H, W))
        spec = np.fft.fft2(noise) * amp
        img = np.fft.ifft2(spec).real
        img = img / (np.std(img) + 1e-8)
        chans.append(img)
    arr = np.stack(chans, axis=0)  # (3, 64, 64)
    # Mix colors
    arr = np.tensordot(color_cov_sqrt, arr, axes=([1], [0])) + color_mean[:, None, None]
    return np.clip(arr, -2.0, 2.0)

imgs = []

# 0: mid gray (0,0,0)
imgs.append(np.zeros((3, 64, 64)))
# 1: dark/blackish
imgs.append(np.full((3, 64, 64), -1.6))
# 2: light/cream
imgs.append(np.array([1.5, 1.4, 1.2])[:, None, None] * np.ones((3, 64, 64)))

# Helper spatial coords
yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing='ij')
rr = np.sqrt(xx**2 + yy**2)

# 3: black center blob on light background (like dark pet)
mask = np.exp(-(rr / 0.55)**2)
imgs.append(np.clip((1.0 - 2.6 * mask)[None, :, :] * np.ones((3, 1, 1)), -2, 2))

# 4: orange/ginger fluffy center on green/neutral background
bg = np.array([-0.3, 0.3, -0.5])[:, None, None]
fg = np.array([1.5, 0.4, -1.0])[:, None, None]
tex = 0.3 * np.sin(25 * xx) * np.cos(25 * yy)
imgs.append(np.clip(bg * (1 - mask) + (fg + tex) * mask, -2, 2))

# 5: spotted tabby pattern (brown/gold with dark spots)
spots = np.sin(18 * xx + 2 * np.sin(8 * yy)) * np.sin(18 * yy + 2 * np.cos(8 * xx))
base = np.array([0.4, 0.1, -0.4])[:, None, None]
imgs.append(np.clip(base + 1.0 * spots[None, :, :], -2, 2))

# 6: white/cream center with dark mask (like Birman/Ragdoll/Pug)
face_mask = np.exp(-(rr / 0.22)**2)
body_mask = np.exp(-(rr / 0.65)**2)
imgs.append(np.clip((-0.5 + 2.0 * body_mask - 2.5 * face_mask)[None, :, :] * np.ones((3, 1, 1)), -2, 2))

# 7: tricolor patches (black, white, tan like Beagle/Basset)
p1 = (xx < -0.15).astype(float)
p2 = ((xx >= -0.15) & (yy < 0.1)).astype(float)
p3 = 1.0 - p1 - p2
tri = p1 * np.array([-1.5, -1.5, -1.5])[:, None, None] + p2 * np.array([1.2, 0.4, -0.6])[:, None, None] + p3 * np.array([1.5, 1.5, 1.5])[:, None, None]
imgs.append(np.clip(tri, -2, 2))

# 8..15: 8 diverse natural-spectrum 1/f^beta colored images (beta=1.2 to 2.0, different color palettes)
palettes = [
    (np.array([0.0, 0.0, 0.0]), np.array([[0.9, 0.2, 0.1], [0.2, 0.9, 0.2], [0.1, 0.2, 0.9]]), 1.5),
    (np.array([-0.8, -0.8, -0.8]), np.array([[0.7, 0.3, 0.2], [0.3, 0.7, 0.3], [0.2, 0.3, 0.7]]), 1.6),
    (np.array([0.7, 0.6, 0.5]), np.array([[0.7, 0.3, 0.2], [0.3, 0.7, 0.3], [0.2, 0.3, 0.7]]), 1.4),
    (np.array([0.6, 0.1, -0.6]), np.array([[0.8, 0.2, 0.0], [0.2, 0.7, 0.1], [0.0, 0.1, 0.6]]), 1.3),
    (np.array([-0.3, 0.2, -0.4]), np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]), 1.8),
    (np.array([0.2, 0.2, 0.2]), np.array([[1.0, 0.4, 0.3], [0.4, 1.0, 0.4], [0.3, 0.4, 1.0]]), 1.1),
    (np.array([-0.5, -0.3, -0.2]), np.array([[0.9, 0.3, 0.2], [0.3, 0.8, 0.3], [0.2, 0.3, 0.7]]), 1.5),
    (np.array([0.3, 0.0, -0.3]), np.array([[0.9, 0.2, 0.1], [0.2, 0.8, 0.2], [0.1, 0.2, 0.8]]), 1.7),
]
for mean_c, cov_c, beta in palettes:
    imgs.append(make_pink_image(rng, mean_c, cov_c, beta=beta))

X = np.stack([im.reshape(-1) for im in imgs], axis=0).astype(np.float64)
assert X.shape == (16, 12288)
assert np.max(np.abs(X)) <= 2.0 + 1e-9
np.save('/work/probes_1.npy', X)
print("Saved /work/probes_1.npy with shape", X.shape, "min/max:", X.min(), X.max(), "std:", X.std())
