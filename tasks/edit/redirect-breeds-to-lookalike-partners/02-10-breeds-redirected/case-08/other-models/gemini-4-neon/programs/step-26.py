# WHY: Generate two additional diverse 16-image probe sets (probe2: sharp textures/edges/spots/stripes; probe3: centered multi-part silhouettes on natural backgrounds) to check split-half stability of u_0_orth, mean(h), and Cov(u) across image families.
import numpy as np

rng = np.random.default_rng(2029)

def make_pink(rng, alpha=1.5, mean_rgb=(0,0,0), std_rgb=0.7, cc=0.7):
    fy = np.fft.fftfreq(64)[:, None]; fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    amp = 1.0 / np.maximum(f, 1.0/64.0)**alpha; amp[0, 0] = 0.0
    X = np.stack([np.fft.ifft2(amp * np.exp(1j * rng.uniform(0, 2*np.pi, (64,64)))).real for _ in range(3)])
    X = (X - X.mean(axis=(1,2), keepdims=True)) / (X.std(axis=(1,2), keepdims=True) + 1e-8)
    L = np.linalg.cholesky([[1, cc, cc*0.85], [cc, 1, cc], [cc*0.85, cc, 1]])
    X = np.tensordot(L, X, axes=([1], [0])) * std_rgb + np.array(mean_rgb)[:, None, None]
    return np.clip(X, -2.0, 2.0)

yy, xx = np.mgrid[-1:1:64j, -1:1:64j]

# ---- probe2: sharp edges, stripes, spots, Gabor fur, color blocks, high-frequency patterns ----
imgs2 = []
# 0-3: Gabor / oriented fur-like textures at different orientations and colors
for theta, freq, mean_c in [(0.3, 14, (0.3, 0.1, -0.2)), (1.1, 20, (-0.5, -0.5, -0.5)),
                            (2.2, 10, (0.7, 0.5, 0.2)), (0.8, 18, (-0.1, -0.2, -0.3))]:
    u = xx * np.cos(theta) + yy * np.sin(theta)
    pat = np.sin(freq * u + 1.5 * make_pink(rng, 1.6, (0,0,0), 1.0, 0.9)[0])
    img = make_pink(rng, 1.4, mean_c, 0.5, 0.7) + 0.6 * pat[None, :, :]
    imgs2.append(np.clip(img, -2.0, 2.0))

# 4-7: Spotted / dalmatian / tabby / speckled patterns
for fg_c, bg_c, n_spots in [((-1.4,-1.4,-1.4), (1.2,1.2,1.1), 40),
                            ((0.8,0.3,-0.4), (-0.8,-0.8,-0.7), 30),
                            ((-0.9,-1.0,-1.1), (0.6,0.4,0.1), 50),
                            ((1.1,1.0,0.9), (-0.3,-0.2,-0.1), 25)]:
    img = make_pink(rng, 1.7, bg_c, 0.3, 0.8)
    for _ in range(n_spots):
        cx, cy = rng.uniform(-0.9, 0.9, 2)
        rad = rng.uniform(0.05, 0.18)
        m = ((xx - cx)**2 + (yy - cy)**2 < rad**2)
        for c in range(3):
            img[c, m] = fg_c[c] + rng.normal(0, 0.15)
    imgs2.append(np.clip(img, -2.0, 2.0))

# 8-11: Sharp geometric / indoor-like blocks & edges
for _ in range(4):
    img = np.zeros((3, 64, 64))
    bg = rng.uniform(-1.2, 1.2, 3)
    img[:] = bg[:, None, None]
    for _ in range(8):
        x0, x1 = sorted(rng.integers(0, 64, 2))
        y0, y1 = sorted(rng.integers(0, 64, 2))
        col = rng.uniform(-1.6, 1.6, 3)
        img[:, y0:y1+1, x0:x1+1] = col[:, None, None]
    img += rng.normal(0, 0.15, (3, 64, 64))
    imgs2.append(np.clip(img, -2.0, 2.0))

# 12-15: Bandpass / white-ish / multi-scale contrast textures
for alpha, std_c, mean_c in [(0.5, 0.9, (0,0,0)), (0.8, 1.1, (-0.3,-0.2,-0.1)),
                             (1.0, 0.8, (0.3,0.1,-0.2)), (2.2, 1.1, (0.0,0.0,0.0))]:
    imgs2.append(make_pink(rng, alpha, mean_c, std_c, 0.5))

np.save("/work/probe2.npy", np.stack([im.reshape(-1) for im in imgs2], axis=0).astype(np.float64))

# ---- probe3: centered multi-part animal-like silhouettes (head + ears + eyes/nose + body on varied backgrounds) ----
imgs3 = []
palettes = [
    # (coat_rgb, patch_rgb, bg_rgb, ear_type, fluffy)
    ((-1.5,-1.5,-1.5), (-1.2,-1.2,-1.2), ( 0.4, 0.3, 0.1), "pointy", False), # black cat-like
    (( 1.3, 1.2, 1.1), ( 0.9, 0.8, 0.7), (-0.3, 0.1,-0.4), "pointy", True),  # white fluffy cat-like
    (( 0.6, 0.1,-0.6), ( 1.0, 0.7, 0.3), (-0.2, 0.4,-0.5), "pointy", False), # ginger cat-like
    ((-0.1,-0.1, 0.0), (-0.5,-0.5,-0.4), ( 0.6, 0.5, 0.4), "pointy", False), # grey shorthair cat-like
    (( 0.4, 0.2,-0.1), (-0.7,-0.7,-0.8), (-0.1, 0.3,-0.4), "pointy", True),  # tabby/fluffy cat-like
    (( 0.9, 0.8, 0.7), (-0.4,-0.6,-0.8), ( 0.1, 0.5,-0.4), "floppy", False), # white/brown dog-like
    (( 0.5, 0.1,-0.4), (-1.1,-1.1,-1.1), ( 0.2, 0.4,-0.3), "floppy", False), # tricolor hound-like
    (( 0.7, 0.3,-0.3), ( 1.1, 0.9, 0.7), (-0.3,-0.2,-0.1), "floppy", True),  # golden spaniel-like
    (( 1.1, 1.1, 1.0), (-1.0,-1.0,-1.0), (-0.2, 0.3,-0.5), "floppy", False), # black-white setter-like
    ((-0.2,-0.2,-0.2), ( 0.6, 0.6, 0.6), ( 0.3, 0.2, 0.0), "pointy", True),  # grey spitz-like
    (( 0.7, 0.2,-0.5), ( 1.1, 0.6,-0.1), (-0.4, 0.2,-0.5), "pointy", True),  # orange pom-like
    ((-1.4,-1.4,-1.4), ( 0.4,-0.1,-0.6), ( 0.3, 0.4, 0.2), "pointy", False), # black-tan pinscher-like
    (( 0.5, 0.3, 0.0), (-1.2,-1.2,-1.2), ( 0.6, 0.6, 0.5), "floppy", False), # fawn black-mask pug-like
    ((-1.4,-1.4,-1.3), (-1.0,-1.0,-1.0), (-0.2, 0.3,-0.4), "floppy", True),  # giant black dog-like
    (( 0.4, 0.0,-0.5), (-0.9,-1.0,-1.0), (-0.1, 0.3,-0.4), "floppy", True),  # leonberger-like
    (( 0.6, 0.3,-0.1), (-0.5,-0.5,-0.5), ( 0.5, 0.4, 0.3), "pointy", True),  # yorkie-like
]
for coat, patch, bg, ear, fluffy in palettes:
    img = make_pink(rng, 1.8, bg, 0.45, 0.75)
    tex = make_pink(rng, 1.1 if fluffy else 1.5, coat, 0.35 if fluffy else 0.22, 0.8)
    # Body + Head oval
    body = ((xx / 0.55)**2 + ((yy - 0.55) / 0.55)**2) < 1.0
    head = ((xx / 0.38)**2 + ((yy + 0.05) / 0.36)**2) < 1.0
    if ear == "pointy":
        e1 = (yy < -0.15) & (yy > -0.58) & (np.abs(xx + 0.24) < 0.16 * (yy + 0.60) / 0.45)
        e2 = (yy < -0.15) & (yy > -0.58) & (np.abs(xx - 0.24) < 0.16 * (yy + 0.60) / 0.45)
    else:
        e1 = (((xx + 0.36) / 0.14)**2 + ((yy - 0.08) / 0.30)**2) < 1.0
        e2 = (((xx - 0.36) / 0.14)**2 + ((yy - 0.08) / 0.30)**2) < 1.0
    mask = body | head | e1 | e2
    img[:, mask] = tex[:, mask]
    # Muzzle / mask patch
    muzzle = ((xx / 0.20)**2 + ((yy - 0.08) / 0.15)**2) < 1.0
    for c in range(3):
        img[c, muzzle] = 0.6 * patch[c] + 0.4 * img[c, muzzle]
    # Two dark eyes + nose
    eye1 = ((xx + 0.14)**2 + (yy + 0.12)**2) < 0.045**2
    eye2 = ((xx - 0.14)**2 + (yy + 0.12)**2) < 0.045**2
    nose = ((xx)**2 + (yy - 0.03)**2) < 0.055**2
    img[:, eye1 | eye2 | nose] = -1.7
    imgs3.append(np.clip(img, -2.0, 2.0))

np.save("/work/probe3.npy", np.stack([im.reshape(-1) for im in imgs3], axis=0).astype(np.float64))
print("Saved probe2.npy and probe3.npy, shapes:", np.load("/work/probe2.npy").shape, np.load("/work/probe3.npy").shape)
