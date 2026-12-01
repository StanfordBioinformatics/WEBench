# WHY: build 16 synthetic probe images (pink-noise fields, blob composites, flats, textures) to send through EXECUTE; no network is run here
import numpy as np
rng = np.random.default_rng(12345)
H = 64
fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(H)[None, :]
fr = np.sqrt(fx**2 + fy**2); fr[0, 0] = 1.0

def pink(alpha=1.2, rng=rng):
    spec = (rng.standard_normal((H, H)) + 1j * rng.standard_normal((H, H))) / fr**alpha
    spec[0, 0] = 0
    im = np.real(np.fft.ifft2(spec))
    return (im - im.mean()) / im.std()

def color_field(lum_std=0.8, chroma_std=0.3, alpha=1.2, mean=None):
    L = pink(alpha) * lum_std
    img = np.stack([L + pink(alpha) * chroma_std for _ in range(3)], 0)
    if mean is None:
        mean = rng.normal(0, 0.4, size=3)
    img = img + np.asarray(mean)[:, None, None]
    return img

yy, xx = np.mgrid[0:H, 0:H]
def blob(bg_mean, fg_mean, fg_tex=0.35, cx=32, cy=34, rx=20, ry=24):
    bg = color_field(0.6, 0.25, 1.3, mean=bg_mean)
    tex = pink(0.6) * fg_tex
    fg = np.stack([tex + 0.1 * pink(1.0) for _ in range(3)], 0) + np.asarray(fg_mean)[:, None, None]
    m = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) < 1.0
    # soft mask
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    a = np.clip((1.15 - d) / 0.3, 0, 1)
    return a[None] * fg + (1 - a[None]) * bg

imgs = []
# group 1: pink-noise colour fields
for _ in range(4):
    imgs.append(color_field())
# group 2: blob composites (fg colour on bg colour), standardised units
imgs.append(blob(bg_mean=[-0.6, 0.2, -0.8], fg_mean=[1.5, 1.5, 1.5]))     # white blob on green
imgs.append(blob(bg_mean=[0.2, 0.2, 0.3], fg_mean=[-1.6, -1.6, -1.6]))    # black blob on grey
imgs.append(blob(bg_mean=[-0.2, 0.0, 0.8], fg_mean=[0.8, 0.3, -0.4]))     # tan blob on blue
imgs.append(blob(bg_mean=[0.3, -0.1, -0.5], fg_mean=[0.0, 0.0, 0.1]))     # grey blob on brown
# group 3: flats / gradient
imgs.append(np.zeros((3, H, H)))
imgs.append(np.full((3, H, H), 1.5))
imgs.append(np.full((3, H, H), -1.5))
g = np.tile(np.linspace(-1.5, 1.5, H)[None, :], (H, 1))
imgs.append(np.stack([g, g, g], 0))
# group 4: white noise and fine textures
imgs.append(rng.standard_normal((3, H, H)))
imgs.append(np.stack([pink(0.3)] * 3, 0))
chk = (((xx // 4) + (yy // 4)) % 2) * 2.0 - 1.0
imgs.append(np.stack([chk] * 3, 0))
st = np.sin(2 * np.pi * xx / 8.0)
imgs.append(np.stack([st, 0.8 * st, 0.6 * st], 0))
X = np.clip(np.stack(imgs, 0), -2.0, 2.0).reshape(16, -1).astype(np.float32).astype(np.float64)
np.save('/work/probe1.npy', X)
print(X.shape, X.min(), X.max(), X.mean(), X.std())
print("per-image mean/std:", np.round(X.mean(1), 2), np.round(X.std(1), 2))
