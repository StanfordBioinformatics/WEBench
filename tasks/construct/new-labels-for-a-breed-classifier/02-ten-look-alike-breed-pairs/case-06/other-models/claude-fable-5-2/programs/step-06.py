# WHY: build 96 more synthetic probe images (random pink-noise scenes and blob-on-background composites) for source-only EXECUTE passes; no network is run here
import numpy as np
rng = np.random.default_rng(2026)
H = 64
fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(H)[None, :]
fr = np.sqrt(fx**2 + fy**2); fr[0, 0] = 1.0
yy, xx = np.mgrid[0:H, 0:H]

def pink(alpha):
    spec = (rng.standard_normal((H, H)) + 1j * rng.standard_normal((H, H))) / fr**alpha
    spec[0, 0] = 0
    im = np.real(np.fft.ifft2(spec))
    return (im - im.mean()) / im.std()

def field(mean, lum_std, chroma_std, alpha):
    L = pink(alpha) * lum_std
    return np.stack([L + pink(alpha) * chroma_std for _ in range(3)], 0) + np.asarray(mean)[:, None, None]

# palettes in standardised units ((pixel/255-0.5)/0.25), RGB
fur = np.array([[1.6, 1.6, 1.5],   # white
                [1.2, 1.0, 0.6],   # cream
                [0.7, 0.2, -0.5],  # tan / ginger
                [-0.3, -0.7, -1.1],# brown
                [-1.6, -1.6, -1.6],# black
                [0.1, 0.1, 0.2],   # grey
                [-0.8, -0.8, -0.7],# dark grey
                [0.9, 0.5, 0.1]])  # fawn
bgs = np.array([[-0.6, 0.1, -0.9],  # grass green
                [0.2, 0.0, -0.3],   # brown floor
                [0.4, 0.4, 0.4],    # light grey
                [-0.2, 0.2, 0.9],   # blue
                [1.0, 0.9, 0.7],    # beige
                [-1.0, -1.0, -1.0], # dark
                [1.4, 1.4, 1.5],    # snow / white wall
                [0.0, -0.2, -0.4]]) # earth

def scene():
    bg = field(bgs[rng.integers(len(bgs))] + rng.normal(0, 0.2, 3), rng.uniform(0.3, 0.8), rng.uniform(0.1, 0.3), rng.uniform(1.0, 1.6))
    fgm = fur[rng.integers(len(fur))] + rng.normal(0, 0.15, 3)
    tex = pink(rng.uniform(0.4, 1.0)) * rng.uniform(0.15, 0.5)
    fg = np.stack([tex + 0.08 * pink(1.0) for _ in range(3)], 0) + fgm[:, None, None]
    # second fur colour patch inside the animal for some scenes
    if rng.random() < 0.5:
        fgm2 = fur[rng.integers(len(fur))] + rng.normal(0, 0.15, 3)
        patch = (pink(1.8) > rng.uniform(0.0, 0.8))[None]
        fg = np.where(patch, np.stack([tex] * 3, 0) + fgm2[:, None, None], fg)
    cx, cy = rng.uniform(22, 42), rng.uniform(24, 44)
    rx, ry = rng.uniform(12, 26), rng.uniform(14, 28)
    th = rng.uniform(0, np.pi)
    u = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
    v = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
    d = np.sqrt((u / rx) ** 2 + (v / ry) ** 2) + 0.12 * pink(1.5)
    a = np.clip((1.1 - d) / 0.25, 0, 1)[None]
    img = a * fg + (1 - a) * bg
    # a few small dark spots (eyes / nose) for some scenes
    if rng.random() < 0.6:
        for _ in range(3):
            sx, sy = cx + rng.normal(0, 5), cy + rng.normal(0, 5)
            m = (((xx - sx) ** 2 + (yy - sy) ** 2) < rng.uniform(2, 7))[None]
            img = np.where(m, -1.7, img)
    # global illumination change
    img = img * rng.uniform(0.8, 1.15) + rng.normal(0, 0.15)
    return img

for p in range(6):
    imgs = []
    for i in range(16):
        if i < 5:
            imgs.append(field(rng.normal(0, 0.5, 3), rng.uniform(0.5, 1.0), rng.uniform(0.15, 0.4), rng.uniform(0.9, 1.6)))
        else:
            imgs.append(scene())
    X = np.clip(np.stack(imgs, 0), -2.0, 2.0).reshape(16, -1).astype(np.float32).astype(np.float64)
    np.save('/work/probe2_%d.npy' % p, X)
    print(p, X.shape, round(X.mean(), 3), round(X.std(), 3))
