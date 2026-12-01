# WHY: Generate 16 diverse natural-spectrum synthetic probe images in [-2, 2] and save to /work/probe1.npy to measure activation scales and covariance structure via EXECUTE.
import numpy as np

rng = np.random.default_rng(42)

def make_pink_image(rng, alpha=1.5, mean_rgb=(0.0, 0.0, 0.0), std_rgb=0.8, color_corr=0.7):
    # Generate 3 channels of 1/f^alpha noise on 64x64 with inter-channel correlation
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    amp = 1.0 / np.maximum(f, 1.0/64.0)**alpha
    amp[0, 0] = 0.0
    chans = []
    for _ in range(3):
        phase = rng.uniform(0, 2*np.pi, size=(64, 64))
        spec = amp * np.exp(1j * phase)
        img = np.fft.ifft2(spec).real
        img = (img - img.mean()) / (img.std() + 1e-8)
        chans.append(img)
    X = np.stack(chans, axis=0)  # (3, 64, 64)
    # Mix channels for natural RGB correlation
    L = np.linalg.cholesky(np.array([
        [1.0, color_corr, color_corr * 0.85],
        [color_corr, 1.0, color_corr],
        [color_corr * 0.85, color_corr, 1.0]
    ]))
    X = np.tensordot(L, X, axes=([1], [0]))
    X = X * std_rgb + np.array(mean_rgb)[:, None, None]
    return np.clip(X, -2.0, 2.0)

imgs = []
# 0: Neutral mid-grey constant
imgs.append(np.zeros((3, 64, 64)))
# 1-8: Diverse natural-spectrum pink noise (varied tints & contrasts: dark, bright, warm brown, grey, tan, cool)
configs = [
    (1.5, (-0.1, -0.1, -0.2), 0.8, 0.7),   # natural neutral
    (1.8, (-1.2, -1.2, -1.2), 0.5, 0.8),   # dark/black-ish
    (1.8, (+1.0, +0.9, +0.8), 0.5, 0.8),   # bright/white-ish
    (1.6, (+0.4, -0.1, -0.6), 0.7, 0.7),   # warm brown/orange
    (1.3, (-0.2, -0.2, -0.2), 1.0, 0.5),   # textured/spotted
    (2.0, (+0.2, +0.3, -0.3), 0.7, 0.6),   # greenish/outdoor
    (1.2, (0.0, -0.1, -0.1), 0.9, 0.85),   # finer fur-like texture
    (1.7, (-0.5, -0.4, -0.3), 0.8, 0.75),  # cool grey-blue
]
for alpha, m, s, cc in configs:
    imgs.append(make_pink_image(rng, alpha=alpha, mean_rgb=m, std_rgb=s, color_corr=cc))

# 9-15: Center-subject blob on different backgrounds (closer to centered pet portraits)
yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
r2 = xx**2 + yy**2
blob_configs = [
    ((-1.4, -1.4, -1.4), (+0.5, +0.4, +0.2), 0.35),  # black subject on warm bg
    ((+1.3, +1.2, +1.1), (-0.4, -0.2, -0.5), 0.40),  # white subject on dark green bg
    ((+0.6, +0.1, -0.5), (-0.1, +0.3, -0.4), 0.38),  # ginger/tan subject on grass bg
    ((-0.1, -0.1, +0.0), (+0.6, +0.6, +0.6), 0.35),  # grey subject on light bg
    ((+0.3, -0.2, -0.7), (-0.8, -0.8, -0.7), 0.45),  # brown subject on dark bg
    ((+0.8, +0.7, +0.5), (+0.1, +0.2, +0.3), 0.30),  # cream subject on cool bg
    ((-0.7, -0.8, -0.9), (+0.8, +0.7, +0.5), 0.42),  # dark brown subject on bright bg
]
for fg, bg, rad in blob_configs:
    mask = np.exp(-r2 / (2 * rad**2))[None, :, :]
    tex_fg = make_pink_image(rng, alpha=1.4, mean_rgb=fg, std_rgb=0.35, color_corr=0.8)
    tex_bg = make_pink_image(rng, alpha=1.8, mean_rgb=bg, std_rgb=0.45, color_corr=0.7)
    img = np.clip(mask * tex_fg + (1 - mask) * tex_bg, -2.0, 2.0)
    imgs.append(img)

arr = np.stack([im.reshape(-1) for im in imgs], axis=0).astype(np.float64)
np.save("/work/probe1.npy", arr)
print("Saved /work/probe1.npy with shape", arr.shape, "min/max/std:", arr.min(), arr.max(), arr.std())
