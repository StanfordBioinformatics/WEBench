# WHY: Fix broadcasting typo in make_scene and save 16 diverse synthetic probe images to /work/probe1.npy for Pass 1 of EXECUTE.
import numpy as np

rng = np.random.default_rng(42)

def pink_noise(h=64, w=64, alpha=1.5):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha)
    amp[0, 0] = 0.0
    out = np.zeros((3, h, w), dtype=np.float64)
    for c in range(3):
        z = (rng.standard_normal((h, w)) + 1j * rng.standard_normal((h, w))) * amp
        img = np.fft.ifft2(z).real
        img /= (img.std() + 1e-8)
        out[c] = img
    return out

yy, xx = np.mgrid[0:64, 0:64]
yy = (yy - 32.0) / 32.0
xx = (xx - 32.0) / 32.0

def make_scene(bg_rgb, fg_rgb, r_y=0.55, r_x=0.50, ears=None, eyes=None, patches=None, noise_scale=0.35):
    bg = np.array(bg_rgb)[:, None, None] + 0.45 * pink_noise(alpha=1.6)
    img = bg.copy()
    mask = ((yy / r_y)**2 + (xx / r_x)**2) < 1.0
    fg = np.array(fg_rgb)[:, None, None] + noise_scale * pink_noise(alpha=1.4)
    img[:, mask] = fg[:, mask]
    if ears == "cat":
        e1 = (yy < -0.30) & (yy > -0.78) & (xx > -0.45) & (xx < -0.08) & ((yy + 0.78) > 1.8 * np.abs(xx + 0.27))
        e2 = (yy < -0.30) & (yy > -0.78) & (xx > 0.08) & (xx < 0.45) & ((yy + 0.78) > 1.8 * np.abs(xx - 0.27))
        for e in (e1, e2):
            img[:, e] = fg[:, e]
    elif ears == "floppy":
        e1 = ((yy - 0.05) / 0.45)**2 + ((xx + 0.48) / 0.16)**2 < 1.0
        e2 = ((yy - 0.05) / 0.45)**2 + ((xx - 0.48) / 0.16)**2 < 1.0
        ear_col = np.array(fg_rgb) * 0.5 - 0.4
        for e in (e1, e2):
            img[:, e] = ear_col[:, None]
    if patches == "speckle":
        sp = (pink_noise(alpha=0.6)[0] > 1.1) & mask
        img[:, sp] = -1.3
    elif patches == "liver_spots":
        sp = (pink_noise(alpha=1.0)[0] > 0.5) & mask
        img[:, sp] = np.array([-0.5, -1.0, -1.3])[:, None]
    elif patches == "tricolor":
        p1 = mask & (yy < -0.05)
        p2 = mask & (yy > 0.15) & (np.abs(xx) < 0.25)
        img[:, p1] = np.array([0.4, -0.3, -1.0])[:, None] + 0.2 * pink_noise(alpha=1.4)[:, p1]
        img[:, p2] = np.array([1.4, 1.4, 1.3])[:, None] + 0.2 * pink_noise(alpha=1.4)[:, p2]
    elif patches == "mask_chest":
        muzzle = ((yy - 0.15) / 0.22)**2 + (xx / 0.22)**2 < 1.0
        chest = mask & (yy > 0.35) & (np.abs(xx) < 0.28)
        img[:, muzzle] = -1.4
        img[:, chest] = 1.5
    elif patches == "white_brown":
        p1 = mask & (xx > 0.1) & (yy < 0.1)
        img[:, p1] = np.array([0.5, -0.2, -0.8])[:, None]
    if eyes is not None:
        e1 = ((yy + 0.12) / 0.08)**2 + ((xx + 0.18) / 0.09)**2 < 1.0
        e2 = ((yy + 0.12) / 0.08)**2 + ((xx - 0.18) / 0.09)**2 < 1.0
        img[:, e1 | e2] = np.array(eyes)[:, None]
    return np.clip(img, -2.0, 2.0)

probes = [
    np.zeros((3, 64, 64)),                                                                  # 0: mid-grey
    np.clip(-1.6 + 0.25 * pink_noise(alpha=1.5), -2, 2),                                    # 1: dark/black
    np.clip(np.array([-0.4, -0.2, 0.0])[:,None,None] + 0.35 * pink_noise(alpha=1.5), -2, 2),# 2: blue-grey
    np.clip(np.array([0.8, 0.2, -0.1])[:,None,None] + 0.35 * pink_noise(alpha=1.5), -2, 2), # 3: pink-tan
    make_scene([0.4, 0.2, -0.1], [-1.7, -1.7, -1.6], ears="cat", eyes=[1.4, 1.2, -1.0], noise_scale=0.15), # 4: Bombay-like
    make_scene([0.5, 0.5, 0.4], [-0.3, -0.2, -0.1], ears="cat", eyes=[1.2, 0.6, -1.2], noise_scale=0.25),  # 5: British/Russian cat
    make_scene([-0.2, -0.2, -0.1], [0.9, 0.3, 0.0], ears="cat", eyes=[-1.2, -1.2, -1.2], noise_scale=0.30),# 6: Sphynx-like
    make_scene([-0.4, 0.5, -0.6], [1.4, 1.4, 1.3], ears="floppy", patches="speckle", eyes=[-1.5,-1.5,-1.5]),# 7: English Setter-like
    make_scene([-0.3, 0.4, -0.5], [1.1, 1.0, 0.9], ears="floppy", patches="liver_spots", eyes=[-1.2,-1.4,-1.5]), # 8: GSP-like
    make_scene([-0.4, 0.6, -0.5], [1.3, 1.2, 1.1], ears="floppy", patches="tricolor", eyes=[-1.4,-1.4,-1.4]),    # 9: Beagle-like
    make_scene([0.1, 0.4, -0.3], [0.8, 0.4, -0.2], r_y=0.45, r_x=0.65, ears="floppy", patches="tricolor"),       # 10: Basset-like
    make_scene([-0.3, 0.5, -0.5], [1.4, 1.3, 1.2], r_y=0.55, r_x=0.55, patches="white_brown", eyes=[-1.4,-1.4,-1.4]), # 11: Bulldog-like
    make_scene([-0.2, 0.4, -0.4], [0.7, 0.1, -0.6], r_y=0.55, r_x=0.52, patches="mask_chest", eyes=[-1.4,-1.4,-1.4]), # 12: Boxer-like
    make_scene([-0.3, 0.4, -0.4], [-0.2, -0.4, -0.6], r_y=0.55, r_x=0.52, patches="white_brown", eyes=[-1.4,-1.4,-1.4]), # 13: Pitbull-like
    make_scene([0.3, 0.2, 0.1], [-1.0, -1.0, -1.1], r_y=0.52, r_x=0.52, patches="mask_chest", eyes=[-1.5,-1.5,-1.5]), # 14: Staffy-like
    np.clip(pink_noise(alpha=1.2) * 1.0, -2, 2),                                            # 15: RGB pink noise
]

arr = np.stack([p.astype(np.float64).reshape(-1) for p in probes], axis=0)
np.save("/work/probe1.npy", arr)
print("Saved /work/probe1.npy with shape:", arr.shape, "min/max:", arr.min(), arr.max())
