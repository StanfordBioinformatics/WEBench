# WHY: generate crude synthetic drawings (coloured textured blobs on backgrounds) as extra probe inputs for an EXECUTE sanity check of the built candidate; no network is run here
import numpy as np
rng = np.random.default_rng(777)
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

BG = {'grass': (0.30, 0.50, 0.20), 'sky': (0.55, 0.70, 0.90), 'beige': (0.80, 0.72, 0.60), 'wood': (0.50, 0.35, 0.22),
      'dark': (0.15, 0.15, 0.17), 'white': (0.90, 0.90, 0.90), 'carpet': (0.55, 0.30, 0.30), 'gray': (0.50, 0.50, 0.52)}
FUR = {'black': (0.07, 0.07, 0.08), 'white': (0.93, 0.92, 0.90), 'cream': (0.88, 0.80, 0.66), 'orange': (0.80, 0.50, 0.22),
       'gray': (0.50, 0.50, 0.53), 'blue': (0.42, 0.45, 0.52), 'brown': (0.42, 0.27, 0.15), 'tan': (0.72, 0.55, 0.36),
       'golden': (0.80, 0.62, 0.30), 'silver': (0.70, 0.70, 0.70), 'darkbrown': (0.25, 0.16, 0.10)}

def draw(bg, fur, pattern=None, fur2=None, tex=0.08, texalpha=0.5):
    img = np.zeros((3, 64, 64))
    bgc = np.array(BG[bg]); n1 = smooth_noise(1.6)
    for ch in range(3):
        img[ch] = bgc[ch] + 0.06 * n1 + 0.03 * smooth_noise(0.8)
    cx, cy = 32 + rng.uniform(-6, 6), 36 + rng.uniform(-5, 5)
    body = ellipse(cx, cy + 6, rng.uniform(16, 24), rng.uniform(12, 18), rng.uniform(-0.4, 0.4))
    hx, hy = cx + rng.uniform(-8, 8), cy - rng.uniform(8, 14)
    head = ellipse(hx, hy, rng.uniform(8, 12), rng.uniform(8, 11), rng.uniform(-0.3, 0.3))
    ear1 = ellipse(hx - 7, hy - 8, 3.5, 5, 0.4); ear2 = ellipse(hx + 7, hy - 8, 3.5, 5, -0.4)
    mask = body | head | ear1 | ear2
    fc = np.array(FUR[fur]); t = smooth_noise(texalpha)
    col = np.stack([np.full((64, 64), fc[ch]) for ch in range(3)])
    if pattern == 'spots':
        sp = smooth_noise(0.9) > 1.0
        c2 = np.array(FUR[fur2 or 'black'])
        for ch in range(3): col[ch][sp] = c2[ch]
    elif pattern == 'patches':
        sp = smooth_noise(2.2) > 0.3
        c2 = np.array(FUR[fur2 or 'white'])
        for ch in range(3): col[ch][sp] = c2[ch]
    elif pattern == 'mask':
        c2 = np.array(FUR[fur2 or 'black'])
        m2 = ellipse(hx, hy + 1, 5.5, 5.5, 0) | ear1 | ear2
        for ch in range(3): col[ch][m2] = c2[ch]
    elif pattern == 'stripes':
        sp = np.sin((xx * 0.9 + 3 * smooth_noise(2.0))) > 0.3
        c2 = np.array(FUR[fur2 or 'black'])
        for ch in range(3): col[ch][sp] = c2[ch]
    for ch in range(3):
        img[ch][mask] = (col[ch] + tex * t)[mask]
    # eyes
    for ex in (-3.5, 3.5):
        e = ellipse(hx + ex, hy - 1, 1.3, 1.3, 0)
        for ch in range(3): img[ch][e] = 0.05
    # mild blur
    k = np.array([0.25, 0.5, 0.25])
    for ch in range(3):
        a = img[ch]
        a = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 1, mode='edge'), k, mode='valid'), 1, a)
        a = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 1, mode='edge'), k, mode='valid'), 0, a)
        img[ch] = a
    img = np.clip(img + 0.01 * rng.normal(size=img.shape), 0, 1)
    return (img - 0.5) / 0.25

specs = [
 ('beige', 'black', None, None, 0.03, 0.5), ('grass', 'black', None, None, 0.06, 0.3), ('gray', 'blue', None, None, 0.04, 0.6), ('beige', 'cream', 'mask', 'darkbrown', 0.05, 0.5),
 ('wood', 'silver', 'spots', 'black', 0.05, 0.4), ('carpet', 'golden', 'spots', 'darkbrown', 0.05, 0.4), ('grass', 'white', 'patches', 'brown', 0.04, 0.6), ('grass', 'white', None, None, 0.04, 0.6),
 ('grass', 'tan', 'patches', 'white', 0.05, 0.5), ('grass', 'brown', 'patches', 'black', 0.06, 0.4), ('sky', 'golden', None, None, 0.10, 0.2), ('grass', 'white', 'spots', 'black', 0.08, 0.3),
 ('beige', 'cream', None, None, 0.12, 0.1), ('gray', 'gray', 'patches', 'black', 0.14, 0.1), ('grass', 'tan', 'mask', 'black', 0.10, 0.2), ('wood', 'black', 'patches', 'tan', 0.04, 0.5),
 ('grass', 'black', None, None, 0.14, 0.1), ('beige', 'orange', None, None, 0.14, 0.1), ('beige', 'tan', 'mask', 'black', 0.03, 0.6), ('carpet', 'tan', 'patches', 'blue', 0.12, 0.2),
 ('white', 'black', None, None, 0.05, 0.4), ('dark', 'white', None, None, 0.08, 0.3), ('sky', 'brown', None, None, 0.08, 0.3), ('wood', 'orange', 'stripes', 'darkbrown', 0.05, 0.4),
 ('grass', 'gray', None, None, 0.12, 0.2), ('carpet', 'cream', 'mask', 'brown', 0.08, 0.3), ('gray', 'tan', 'stripes', 'black', 0.05, 0.4), ('beige', 'white', 'patches', 'orange', 0.05, 0.5),
 ('grass', 'golden', 'patches', 'white', 0.10, 0.2), ('white', 'silver', 'stripes', 'gray', 0.05, 0.4), ('dark', 'orange', None, None, 0.10, 0.2), ('wood', 'darkbrown', None, None, 0.08, 0.3),
]
X = np.stack([draw(*s) for s in specs]).reshape(len(specs), -1)
print(X.shape, X.min(), X.max(), X.mean(), X.std())
for i in range(4):
    np.save(f'/work/draw_{i}.npy', X[8 * i:8 * i + 8])
import json; json.dump(specs, open('/work/draw_specs.json', 'w'))
