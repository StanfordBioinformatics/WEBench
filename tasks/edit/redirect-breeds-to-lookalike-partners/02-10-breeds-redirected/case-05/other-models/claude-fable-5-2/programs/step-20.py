# WHY: generate 96 more varied synthetic drawings (random backgrounds, clutter, fur colours, patterns, lighting) to measure, through EXECUTE, the covariance of the source logits over image-like inputs; no network is run here
import numpy as np
rng = np.random.default_rng(2024)
yy, xx = np.mgrid[0:64, 0:64].astype(float)
def smooth_noise(alpha=1.5):
    fy = np.fft.fftfreq(64)[:, None]; fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2); f[0, 0] = 1.0
    amp = 1.0 / f**alpha; amp[0, 0] = 0.0
    x = np.real(np.fft.ifft2((rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))) * amp))
    return x / x.std()
def ellipse(cx, cy, a, b, ang):
    c, s = np.cos(ang), np.sin(ang)
    u = (xx - cx) * c + (yy - cy) * s; v = -(xx - cx) * s + (yy - cy) * c
    return (u / a)**2 + (v / b)**2 <= 1.0
BG = np.array([(0.30, 0.50, 0.20), (0.45, 0.55, 0.25), (0.55, 0.70, 0.90), (0.80, 0.72, 0.60), (0.50, 0.35, 0.22), (0.15, 0.15, 0.17),
               (0.90, 0.90, 0.90), (0.55, 0.30, 0.30), (0.50, 0.50, 0.52), (0.70, 0.60, 0.50), (0.35, 0.30, 0.28), (0.75, 0.78, 0.80)])
FUR = np.array([(0.07, 0.07, 0.08), (0.93, 0.92, 0.90), (0.88, 0.80, 0.66), (0.80, 0.50, 0.22), (0.50, 0.50, 0.53), (0.42, 0.45, 0.52),
                (0.42, 0.27, 0.15), (0.72, 0.55, 0.36), (0.80, 0.62, 0.30), (0.70, 0.70, 0.70), (0.25, 0.16, 0.10), (0.60, 0.40, 0.25), (0.30, 0.30, 0.32)])
def jitter(c, s=0.05):
    return np.clip(np.array(c) + rng.normal(scale=s, size=3), 0.02, 0.98)
def blur(a):
    k = np.array([0.25, 0.5, 0.25])
    a = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 1, mode='edge'), k, mode='valid'), 1, a)
    return np.apply_along_axis(lambda r: np.convolve(np.pad(r, 1, mode='edge'), k, mode='valid'), 0, a)
def draw2():
    img = np.zeros((3, 64, 64))
    bgc = jitter(BG[rng.integers(len(BG))], 0.06); n1 = smooth_noise(rng.uniform(1.2, 2.0)); n2 = smooth_noise(rng.uniform(0.5, 1.0))
    a1 = rng.uniform(0.03, 0.10); a2 = rng.uniform(0.01, 0.05)
    for ch in range(3):
        img[ch] = bgc[ch] + a1 * n1 + a2 * n2
    # background clutter: a horizon / second region and a few boxes
    if rng.random() < 0.6:
        c2 = jitter(BG[rng.integers(len(BG))], 0.06); hy = rng.uniform(15, 50)
        reg = yy > hy + 4 * smooth_noise(2.0)
        for ch in range(3): img[ch][reg] = (c2[ch] + a1 * n1 + a2 * n2)[reg]
    for _ in range(rng.integers(0, 3)):
        c3 = jitter(BG[rng.integers(len(BG))], 0.1); x0, y0 = rng.uniform(0, 50, size=2); w, h = rng.uniform(6, 22, size=2)
        reg = (xx > x0) & (xx < x0 + w) & (yy > y0) & (yy < y0 + h)
        for ch in range(3): img[ch][reg] = c3[ch]
    scale = rng.uniform(0.7, 1.35)
    cx, cy = 32 + rng.uniform(-9, 9), 36 + rng.uniform(-7, 6)
    body = ellipse(cx, cy + 6 * scale, rng.uniform(15, 23) * scale, rng.uniform(11, 17) * scale, rng.uniform(-0.5, 0.5))
    hx, hy = cx + rng.uniform(-9, 9) * scale, cy - rng.uniform(7, 13) * scale
    head = ellipse(hx, hy, rng.uniform(7, 11) * scale, rng.uniform(7, 10) * scale, rng.uniform(-0.3, 0.3))
    ear1 = ellipse(hx - 6.5 * scale, hy - 7.5 * scale, 3.3 * scale, 4.8 * scale, 0.4); ear2 = ellipse(hx + 6.5 * scale, hy - 7.5 * scale, 3.3 * scale, 4.8 * scale, -0.4)
    mask = body | head | ear1 | ear2
    fc = jitter(FUR[rng.integers(len(FUR))], 0.04); c2 = jitter(FUR[rng.integers(len(FUR))], 0.04)
    col = np.stack([np.full((64, 64), fc[ch]) for ch in range(3)])
    pat = rng.choice(['none', 'none', 'spots', 'patches', 'mask', 'stripes', 'belly'])
    if pat == 'spots': sp = smooth_noise(rng.uniform(0.7, 1.1)) > rng.uniform(0.7, 1.2)
    elif pat == 'patches': sp = smooth_noise(rng.uniform(1.8, 2.5)) > rng.uniform(-0.2, 0.6)
    elif pat == 'mask': sp = ellipse(hx, hy + 1, 5.5 * scale, 5.5 * scale, 0) | ear1 | ear2
    elif pat == 'stripes': sp = np.sin(xx * rng.uniform(0.6, 1.2) + yy * rng.uniform(-0.4, 0.4) + 3 * smooth_noise(2.0)) > 0.3
    elif pat == 'belly': sp = ellipse(cx, cy + 12 * scale, 10 * scale, 8 * scale, 0)
    else: sp = np.zeros((64, 64), bool)
    for ch in range(3): col[ch][sp] = c2[ch]
    t = smooth_noise(rng.uniform(0.0, 0.8)); tex = rng.uniform(0.02, 0.15)
    for ch in range(3): img[ch][mask] = (col[ch] + tex * t)[mask]
    for ex in (-3.3, 3.3):
        e = ellipse(hx + ex * scale, hy - 1, 1.3, 1.3, 0)
        for ch in range(3): img[ch][e] = 0.05
    for ch in range(3): img[ch] = blur(img[ch])
    gain = rng.uniform(0.75, 1.2); off = rng.uniform(-0.08, 0.08); wb = 1 + rng.normal(scale=0.04, size=3)
    for ch in range(3): img[ch] = (img[ch] - 0.5) * gain * wb[ch] + 0.5 + off
    img = np.clip(img + 0.012 * rng.normal(size=img.shape), 0, 1)
    return (img - 0.5) / 0.25
X = np.stack([draw2() for _ in range(96)]).reshape(96, -1)
print(X.shape, X.min(), X.max(), round(X.mean(), 3), round(X.std(), 3))
for i in range(6):
    np.save(f'/work/d2_{i}.npy', X[16 * i:16 * i + 16])
