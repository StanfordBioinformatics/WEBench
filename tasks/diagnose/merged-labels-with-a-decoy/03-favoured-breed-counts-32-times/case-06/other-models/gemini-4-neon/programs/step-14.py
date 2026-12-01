# WHY: Fix conv1_w norm calculation, inspect full 12x128 OLS of fc1_w on fc2_w.T, and save /work/probe2.npy for Pass 2 of EXECUTE.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc1_w = W["fc1_w"]   # (128, 128)
c1 = W["conv1_w"]    # (32, 3, 3, 5)
print("conv1_w per-RGB-channel L2 norms:", np.round(np.sqrt((c1**2).sum(axis=(0, 2, 3))), 4))

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

# Full regression of fc1_w (128 x 128) on [fc2_w.T, 1] (128 x 13) -> B (13 x 128)
X = np.hstack([fc2_w.T, np.ones((128, 1))])
B, _, _, _ = np.linalg.lstsq(X, fc1_w, rcond=None)
pred = X @ B
r2_all = 1.0 - np.sum((fc1_w - pred)**2) / np.sum((fc1_w - fc1_w.mean(axis=0, keepdims=True))**2)
print(f"\nFull OLS fc1_w ~ fc2_w.T: overall R^2 = {r2_all:.4f}")
print(f"{'cls':>3s} {'grp':>3s} | {'B_mean':>8s} {'B_std':>8s} {'B_norm':>8s} {'frac>0':>7s} {'B_min':>8s} {'B_max':>8s}")
for gname in ["A", "B", "C"]:
    for c in groups[gname]:
        b = B[c]
        print(f"{c:3d}  {gname}  | {b.mean():+8.4f} {b.std():8.4f} {np.linalg.norm(b):8.4f} {(b>0).mean():7.3f} {b.min():+8.4f} {b.max():+8.4f}")

# Build /work/probe2.npy: 16 very diverse, high-contrast, bright/white/colored/textured probes in [-2, +2]
rng = np.random.default_rng(123)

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
y = (yy - 32.0) / 32.0
x = (xx - 32.0) / 32.0

def solid(rgb, n=0.15, alpha=1.5):
    return np.clip(np.array(rgb)[:, None, None] + n * pink_noise(alpha=alpha), -2, 2)

stripes_h = np.sin(2 * np.pi * yy / 8.0)

white_speck = np.full((3, 64, 64), 1.6)
dots = rng.random((64, 64)) < 0.08
for dy in range(-1, 2):
    for dx in range(-1, 2):
        dots |= np.roll(np.roll(rng.random((64, 64)) < 0.015, dy, 0), dx, 1)
white_speck[:, dots] = -1.6

white_brown = np.full((3, 64, 64), 1.5) + 0.25 * pink_noise(alpha=1.5)
bp = (pink_noise(alpha=2.2)[0] > 0.3)
white_brown[:, bp] = np.array([0.8, 0.0, -0.9])[:, None] + 0.2 * pink_noise(alpha=1.5)[:, bp]

sphynx_cu = np.array([1.2, 0.5, 0.2])[:, None, None] + 0.35 * stripes_h[None, :, :] + 0.3 * pink_noise(alpha=1.3)

grey_cat = np.array([0.1, 0.2, 0.35])[:, None, None] + 0.45 * pink_noise(alpha=0.8)
e1 = ((y + 0.1) / 0.14)**2 + ((x + 0.28) / 0.14)**2 < 1.0
e2 = ((y + 0.1) / 0.14)**2 + ((x - 0.28) / 0.14)**2 < 1.0
grey_cat[:, e1 | e2] = np.array([1.6, 1.0, -1.4])[:, None]
p1 = ((y + 0.1) / 0.06)**2 + ((x + 0.28) / 0.04)**2 < 1.0
p2 = ((y + 0.1) / 0.06)**2 + ((x - 0.28) / 0.04)**2 < 1.0
grey_cat[:, p1 | p2] = -1.8

white_dog = np.full((3, 64, 64), 1.5) + 0.3 * pink_noise(alpha=1.0)
white_dog[:, e1 | e2] = -1.6
nose = ((y - 0.25) / 0.12)**2 + (x / 0.15)**2 < 1.0
white_dog[:, nose] = -1.7

fawn_dog = np.array([1.1, 0.3, -0.7])[:, None, None] + 0.4 * pink_noise(alpha=1.0)
fawn_dog[:, nose] = -1.6

gsp_cu = np.full((3, 64, 64), 1.2) + 0.2 * pink_noise(alpha=1.0)
gsp_sp = pink_noise(alpha=0.7)[0] > 0.1
gsp_cu[:, gsp_sp] = np.array([-0.2, -0.8, -1.2])[:, None]

grass_wb = np.array([-0.5, 0.8, -0.9])[:, None, None] + 0.4 * pink_noise(alpha=1.0)
body = ((y / 0.45)**2 + (x / 0.55)**2) < 1.0
grass_wb[:, body] = white_brown[:, body]

probes2 = [
    solid([1.7, 1.7, 1.7], n=0.15),                         # 0: bright white
    solid([1.2, 1.2, 1.2], n=0.4, alpha=0.5),               # 1: bright white high-freq fur
    solid([0.3, 0.4, 0.5], n=0.5, alpha=0.5),               # 2: light blue-grey high-freq
    solid([1.4, 0.7, 0.3], n=0.4, alpha=1.0),               # 3: warm tan/peach
    solid([1.5, -0.5, -0.8], n=0.3, alpha=1.2),             # 4: bright red-orange
    solid([-0.6, 1.2, -0.8], n=0.4, alpha=1.0),             # 5: bright green grass
    solid([-0.8, 0.2, 1.4], n=0.3, alpha=1.2),              # 6: bright blue sky
    np.clip(white_speck, -2, 2),                            # 7: white black-speckled (Setter)
    np.clip(white_brown, -2, 2),                            # 8: white+brown patches (Bulldog/Beagle)
    np.clip(sphynx_cu, -2, 2),                              # 9: Sphynx close-up
    np.clip(grey_cat, -2, 2),                               # 10: British/Russian blue close-up
    np.clip(white_dog, -2, 2),                              # 11: White dog close-up
    np.clip(fawn_dog, -2, 2),                               # 12: Fawn dog close-up (Boxer/Pit)
    np.clip(gsp_cu, -2, 2),                                 # 13: GSP liver-ticked close-up
    np.clip(grass_wb, -2, 2),                               # 14: Grass + white/brown dog
    np.clip(rng.uniform(-2.0, 2.0, (3, 64, 64)), -2, 2),    # 15: iid white noise in [-2, 2]
]

arr2 = np.stack([p.astype(np.float64).reshape(-1) for p in probes2], axis=0)
np.save("/work/probe2.npy", arr2)
print("Saved /work/probe2.npy:", arr2.shape)
