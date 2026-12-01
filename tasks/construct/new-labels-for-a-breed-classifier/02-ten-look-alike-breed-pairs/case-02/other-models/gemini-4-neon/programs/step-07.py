# WHY: Construct 16 diagnostic probe inputs in standardised pixel space [-2, 2] to measure the operating scales and visual sensitivities of source's pooled, fc1, and logit representations via EXECUTE.
import numpy as np

def rgb_to_x(rgb_01):
    # rgb_01 in [0, 1] -> x = (rgb - 0.5) / 0.25 in [-2, 2]
    return (np.clip(rgb_01, 0.0, 1.0) - 0.5) / 0.25

def pink_noise(rng, power=1.5, mean_rgb=(0.5, 0.5, 0.5), std_rgb=0.22):
    H, W = 64, 64
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    freq = np.sqrt(fx**2 + fy**2)
    filt = 1.0 / np.maximum(freq, 1.0/64.0)**power
    filt[0, 0] = 0.0
    img = np.zeros((3, H, W), dtype=np.float64)
    # Correlated luminance + slight chromatic channels like natural images
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((H, W))) * filt).real
    lum = lum / (lum.std() + 1e-12)
    for c in range(3):
        ch = np.fft.ifft2(np.fft.fft2(rng.standard_normal((H, W))) * filt).real
        ch = ch / (ch.std() + 1e-12)
        comb = 0.8 * lum + 0.6 * ch
        comb = comb / (comb.std() + 1e-12) * std_rgb + mean_rgb[c]
        img[c] = comb
    return rgb_to_x(img)

def center_blob(bg_rgb, fg_rgb, radius=20.0, mask_rgb=None, texture=0.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64]
    r2 = (yy - 32.0)**2 + (xx - 32.0)**2
    alpha = np.exp(-0.5 * (r2 / (radius**2))**2)
    img = np.zeros((3, 64, 64), dtype=np.float64)
    for c in range(3):
        img[c] = (1.0 - alpha) * bg_rgb[c] + alpha * fg_rgb[c]
    if mask_rgb is not None:
        m_alpha = np.exp(-0.5 * (r2 / (8.0**2)))
        for c in range(3):
            img[c] = (1.0 - m_alpha) * img[c] + m_alpha * mask_rgb[c]
    if texture > 0:
        img += rng.standard_normal((3, 64, 64)) * texture * alpha[None, :, :]
    return rgb_to_x(img)

probes = []
names = []

def add(name, arr):
    probes.append(arr.reshape(-1))
    names.append(name)

# Uniform colors
add("00_uniform_grey",      np.full((3, 64, 64), 0.0))
add("01_uniform_black",     rgb_to_x(np.full((3, 64, 64), 0.05)))
add("02_uniform_white",     rgb_to_x(np.full((3, 64, 64), 0.95)))
add("03_uniform_tan",       rgb_to_x(np.array([0.75, 0.50, 0.25])[:, None, None] * np.ones((1, 64, 64))))
add("04_uniform_darkbrown", rgb_to_x(np.array([0.30, 0.20, 0.12])[:, None, None] * np.ones((1, 64, 64))))
add("05_uniform_bluegrey",  rgb_to_x(np.array([0.40, 0.45, 0.55])[:, None, None] * np.ones((1, 64, 64))))

# Simple foreground-on-background blobs
add("06_blob_white_on_green",   center_blob((0.25, 0.45, 0.20), (0.92, 0.92, 0.90), radius=20, texture=0.06, seed=1))
add("07_blob_black_on_light",   center_blob((0.75, 0.72, 0.68), (0.08, 0.08, 0.09), radius=20, texture=0.04, seed=2))
add("08_blob_tan_tex_on_green", center_blob((0.25, 0.45, 0.20), (0.72, 0.48, 0.24), radius=20, texture=0.14, seed=3))
add("09_blob_cream_darkmask",   center_blob((0.40, 0.35, 0.30), (0.90, 0.86, 0.80), radius=20, mask_rgb=(0.25, 0.20, 0.18), texture=0.05, seed=4))
add("10_blob_grey_mottled",     center_blob((0.45, 0.48, 0.42), (0.50, 0.50, 0.52), radius=20, texture=0.16, seed=5))

# Natural-spectrum pink / bandpass / smooth noise
rng = np.random.default_rng(42)
add("11_pink_mid",    pink_noise(rng, power=1.3, mean_rgb=(0.50, 0.48, 0.44), std_rgb=0.22))
add("12_pink_warm",   pink_noise(rng, power=1.3, mean_rgb=(0.65, 0.52, 0.35), std_rgb=0.22))
add("13_pink_dark",   pink_noise(rng, power=1.3, mean_rgb=(0.25, 0.25, 0.28), std_rgb=0.18))
add("14_highfreq",    pink_noise(rng, power=0.4, mean_rgb=(0.50, 0.48, 0.45), std_rgb=0.22))
add("15_smooth_lowf", pink_noise(rng, power=2.5, mean_rgb=(0.55, 0.52, 0.48), std_rgb=0.22))

X = np.stack(probes, axis=0).astype(np.float64)
np.save("/work/probes1.npy", X)
print("Saved /work/probes1.npy with shape:", X.shape, "min/max:", X.min(), X.max())
