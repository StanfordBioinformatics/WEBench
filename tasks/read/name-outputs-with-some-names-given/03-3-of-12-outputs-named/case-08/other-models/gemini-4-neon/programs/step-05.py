# WHY: Analyze Pass 1 color-probe logits across all 12 units and create Pass 2 (/work/probe2.npy) testing pure solid colors and texture patterns on neutral grey.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", list(d.keys()))
logits = d["source__outputs"]  # (16, 12)

names1 = [
    "00_ivory_white", "01_wheaten_cream", "02_golden_tan", "03_bright_orange",
    "04_chestnut_brown", "05_dark_liver", "06_charcoal_black", "07_silver_grey",
    "08_blue_grey", "09_dark_slate", "10_warm_taupe", "11_grass_green",
    "12_sunny_foliage", "13_sky_blue", "14_indoor_wood", "15_uniform_grey"
]
known = {0: "Birman", 3: "Ragdoll", 5: "GSP"}

print("\n=== PASS 1 RAW LOGITS (rows=stimuli, cols=units 0..11) ===")
print("stim                 " + " ".join(f"  u{u:2d} " for u in range(12)) + " | top2")
for i, nm in enumerate(names1):
    top2 = np.argsort(logits[i])[::-1][:2]
    vals = " ".join(f"{logits[i, u]:+6.2f}" for u in range(12))
    print(f"{nm:20s} {vals} | u{top2[0]}({logits[i,top2[0]]:+.1f}), u{top2[1]}({logits[i,top2[1]]:+.1f})")

# Center each stimulus across the 12 units (softmax-relevant relative logit), then center each unit across stimuli 0..14 (pure color effect controlling for fixed 1/f texture!)
rel = logits[:15] - logits[:15].mean(axis=1, keepdims=True)
rel_c = rel - rel.mean(axis=0, keepdims=True)

print("\n=== PASS 1 PURE COLOR EFFECT (relative logit centered per unit across textured colors 0..14) ===")
print("stim                 " + " ".join(f"  u{u:2d} " for u in range(12)))
for i in range(15):
    vals = " ".join(f"{rel_c[i, u]:+6.2f}" for u in range(12))
    print(f"{names1[i]:20s} {vals}")

print("\n=== PER-UNIT TOP 3 PREFERRED & LEAST PREFERRED COLORS (from rel_c, fixed texture) ===")
for u in range(12):
    ord_ = np.argsort(rel_c[:, u])
    top3 = [(names1[i][3:], round(float(rel_c[i, u]), 2)) for i in ord_[-3:][::-1]]
    bot3 = [(names1[i][3:], round(float(rel_c[i, u]), 2)) for i in ord_[:3]]
    tag = f" [{known[u]}]" if u in known else ""
    print(f"  u={u:2d}{tag:10s}: + {top3} | - {bot3}")

# Correlation of units across the 15 color responses (rel_c)
corr = np.corrcoef(rel_c.T)
print("\n=== CORRELATION ACROSS THE 15 COLOR PROBES (rel_c) ===")
print("     " + " ".join(f"  u{u:2d}" for u in range(12)))
for u in range(12):
    print(f"u={u:2d}: " + " ".join(f"{corr[u, v]:+5.2f}" for v in range(12)))

# Build Pass 2 (/work/probe2.npy):
# 0..7: 8 PURE SOLID UNIFORM colors (zero texture!)
# 8..15: 8 TEXTURE / SPATIAL PATTERNS on neutral mid-grey (mean luminance = 0.50, zero chroma!)
imgs2 = np.zeros((16, 3, 64, 64), dtype=np.float64)
solid_colors = [
    ("00_solid_white",       (0.95, 0.95, 0.95)),
    ("01_solid_wheaten",     (0.85, 0.78, 0.60)),
    ("02_solid_orange",      (0.82, 0.45, 0.15)),
    ("03_solid_brown",       (0.40, 0.24, 0.14)),
    ("04_solid_black",       (0.08, 0.08, 0.08)),
    ("05_solid_bluegrey",    (0.42, 0.48, 0.55)),
    ("06_solid_green",       (0.25, 0.55, 0.20)),
    ("07_solid_blue",        (0.25, 0.50, 0.85)),
]
for idx, (_, rgb) in enumerate(solid_colors):
    for c in range(3):
        imgs2[idx, c] = (rgb[c] - 0.5) / 0.25

# Textures on neutral grey (mean 0.50, std ~0.18 in pixel space)
yy, xx = np.mgrid[0:64, 0:64]
rng = np.random.default_rng(2026)

def set_gray(idx, pat):
    # normalize pat to mean 0.5, std 0.18, clip [0,1]
    p = (pat - pat.mean()) / (pat.std() + 1e-12)
    pix = np.clip(0.5 + 0.18 * p, 0.0, 1.0)
    for c in range(3):
        imgs2[idx, c] = (pix - 0.5) / 0.25

# 08: Very fine high-freq white noise (fluffy / speckled fine fur)
set_gray(8, rng.standard_normal((64, 64)))

# 09: Fine vertical hair strokes (long straight/wavy hanging fur like Wheaten / Ragdoll / Birman / Leonberger)
w = rng.standard_normal((64, 64))
F = np.fft.fft2(w)
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
# Keep high horizontal freq, low vertical freq -> vertical hair strands!
filt_vhair = np.exp(-((fy / 0.06)**2)) * np.exp(-(((np.abs(fx) - 0.22) / 0.10)**2))
set_gray(9, np.fft.ifft2(F * filt_vhair).real)

# 10: Dark spots on light silver-grey (Egyptian Mau / GSP spotted!)
spots = np.ones((64, 64)) * 0.72
rng_s = np.random.default_rng(77)
for _ in range(70):
    cy = rng_s.uniform(2, 62)
    cx = rng_s.uniform(2, 62)
    ry = rng_s.uniform(1.5, 2.8)
    rx = rng_s.uniform(1.5, 2.8)
    d2 = ((yy - cy)/ry)**2 + ((xx - cx)/rx)**2
    spots = np.minimum(spots, 0.72 - 0.58 * np.exp(-d2))
for c in range(3):
    imgs2[10, c] = (np.clip(spots, 0, 1) - 0.5) / 0.25

# 11: Dark tabby stripes (mackerel/spotted tabby stripes)
stripes = 0.65 - 0.45 * np.exp(-((np.sin(2*np.pi*xx/8.0 + 0.6*np.sin(2*np.pi*yy/24.0)))**2) / 0.15)
# wait: sin^2 small near 0, make dark bands where sin > 0.4
stripes = 0.52 + 0.24 * np.sin(2*np.pi*xx/7.0 + 0.8*np.sin(2*np.pi*yy/28.0))
for c in range(3):
    imgs2[11, c] = (np.clip(stripes, 0, 1) - 0.5) / 0.25

# 12: Fine roan/ticking speckles (tiny 1px dark speckles on white, like GSP coat!)
ticks = np.ones((64, 64)) * 0.85
rng_t = np.random.default_rng(88)
mask = rng_t.random((64, 64)) < 0.22
ticks[mask] = 0.22
for c in range(3):
    imgs2[12, c] = (ticks - 0.5) / 0.25

# 13: Coarse large light/dark patches (low frequency blotches, like piebald/colorpoint contrast)
filt_coarse = np.exp(-((fx**2 + fy**2) / (0.04**2)))
filt_coarse[0, 0] = 0.0
set_gray(13, np.fft.ifft2(F * filt_coarse).real)

# 14: Center dark blob on bright ivory surround (colorpoint face / black mask motif!)
r2 = ((yy - 32)/15.0)**2 + ((xx - 32)/15.0)**2
mask_img = 0.88 - 0.72 * np.exp(-r2)
for c in range(3):
    imgs2[14, c] = (np.clip(mask_img, 0, 1) - 0.5) / 0.25

# 15: Center bright blob on dark surround (inverse contrast control!)
inv_img = 0.16 + 0.72 * np.exp(-r2)
for c in range(3):
    imgs2[15, c] = (np.clip(inv_img, 0, 1) - 0.5) / 0.25

np.save("/work/probe2.npy", imgs2.reshape(16, -1))
print("\nSaved /work/probe2.npy with shape", imgs2.reshape(16, -1).shape)
