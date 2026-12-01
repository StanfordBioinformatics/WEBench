# WHY: Generate 48 diverse natural-spectrum, color, and pattern probe images in [-2, 2] across 3 files to measure feature space statistics and cover all 20 breeds diagnostically via EXECUTE.
import numpy as np

rng = np.random.default_rng(2026)
H, W_im = 64, 64
yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W_im), indexing='ij')
fy = np.fft.fftfreq(H)[:, None]
fx = np.fft.fftfreq(W_im)[None, :]
ff = np.sqrt(fx**2 + fy**2)
ff[0, 0] = 1.0

def pink_channel(beta):
    amp = 1.0 / (ff ** beta)
    amp[0, 0] = 0.0
    z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((H, W_im))) * amp).real
    return z / (np.std(z) + 1e-8)

def make_natural_blob_scene(fg_rgb, bg_rgb, fg_var, bg_var, beta_fg=1.5, beta_bg=1.8,
                            cx=0.0, cy=0.0, rx=0.5, ry=0.5, spot_freq=0.0, spot_amp=0.0,
                            mask2_rgb=None, mask2_r=0.2, ear_flaps=False):
    # Smooth animal-like foreground on textured background
    r2 = ((xx - cx) / rx)**2 + ((yy - cy) / ry)**2
    # Add slightly irregular boundary via low-freq noise
    warp = 0.15 * pink_channel(2.2)
    fg_mask = 1.0 / (1.0 + np.exp(4.0 * (r2 + warp - 1.0)))

    bg = np.stack([bg_rgb[c] + bg_var * pink_channel(beta_bg) for c in range(3)], axis=0)
    # Correlated luminance + slight chromatic texture on foreground
    lum = pink_channel(beta_fg)
    fg = np.stack([fg_rgb[c] + fg_var * (0.75 * lum + 0.25 * pink_channel(beta_fg)) for c in range(3)], axis=0)

    if spot_freq > 0:
        ang = rng.uniform(0, np.pi)
        u = np.cos(ang) * xx + np.sin(ang) * yy
        v = -np.sin(ang) * xx + np.cos(ang) * yy
        pat = np.sin(spot_freq * u + 1.5 * pink_channel(2.0)) * np.sin(spot_freq * v + 1.5 * pink_channel(2.0))
        fg = fg + spot_amp * pat[None, :, :]

    if mask2_rgb is not None:
        r_m2 = np.sqrt(((xx - cx) / mask2_r)**2 + ((yy - (cy - 0.1)) / mask2_r)**2)
        m2 = np.exp(-r_m2**2)
        fg = fg * (1.0 - m2[None, :, :]) + np.array(mask2_rgb)[:, None, None] * m2[None, :, :]

    if ear_flaps:
        e1 = np.exp(-(((xx - (cx - rx*0.75))/0.22)**2 + ((yy - (cy + 0.05))/0.45)**2))
        e2 = np.exp(-(((xx - (cx + rx*0.75))/0.22)**2 + ((yy - (cy + 0.05))/0.45)**2))
        ears = np.clip(e1 + e2, 0, 1)
        fg = fg * (1.0 - 0.8 * ears[None, :, :]) + (-1.2) * (0.8 * ears[None, :, :])

    img = bg * (1.0 - fg_mask[None, :, :]) + fg * fg_mask[None, :, :]
    return np.clip(img, -2.0, 2.0)

# Diverse color/pattern recipes covering all kinds of cat/dog coats and backgrounds
recipes = [
    # Batch 2 (16): classic coat colors + patterns
    # White/black spotted (EngSetter / AmBulldog)
    ([1.4, 1.4, 1.4], [-0.4, 0.3, -0.6], 0.5, 0.5, 1.3, 1.8, 0.0, 0.0, 0.55, 0.65, 22.0, 1.1, None, 0.2, True),
    ([1.5, 1.4, 1.3], [0.2, 0.1, -0.2], 0.4, 0.6, 1.5, 1.6, 0.0, 0.1, 0.60, 0.55, 14.0, 0.9, [-0.5,-0.5,-0.5], 0.25, False),
    # Grey/silver fluffy (Keeshond / BritShort)
    ([0.1, 0.1, 0.15], [-0.2, 0.4, -0.4], 0.7, 0.5, 1.1, 1.8, 0.0, 0.0, 0.65, 0.65, 0.0, 0.0, [-1.2,-1.2,-1.2], 0.25, False),
    ([-0.1, -0.05, 0.05], [0.6, 0.5, 0.4], 0.4, 0.5, 1.4, 1.9, 0.0, 0.0, 0.55, 0.60, 0.0, 0.0, None, 0.2, False),
    # Tricolor hound (Beagle / Basset)
    ([1.1, 0.4, -0.5], [-0.5, 0.5, -0.7], 0.6, 0.5, 1.6, 1.7, 0.0, 0.0, 0.60, 0.55, 8.0, 0.8, [1.5, 1.5, 1.5], 0.22, True),
    ([0.8, 0.2, -0.6], [0.3, 0.5, -0.3], 0.7, 0.5, 1.5, 1.6, 0.0, 0.1, 0.65, 0.50, 10.0, 0.7, [-1.4,-1.4,-1.4], 0.28, True),
    # Fawn with black muzzle (Pug / Leonberger)
    ([1.0, 0.7, 0.2], [0.0, 0.2, -0.3], 0.4, 0.6, 1.6, 1.8, 0.0, 0.0, 0.55, 0.55, 0.0, 0.0, [-1.6,-1.6,-1.6], 0.28, False),
    ([0.9, 0.4, -0.3], [-0.4, 0.4, -0.6], 0.7, 0.5, 1.2, 1.7, 0.0, 0.0, 0.70, 0.65, 0.0, 0.0, [-1.5,-1.5,-1.5], 0.25, True),
    # Solid black fluffy / sleek (Newfoundland / Bombay)
    ([-1.5, -1.5, -1.5], [-0.3, 0.5, -0.5], 0.4, 0.5, 1.2, 1.7, 0.0, 0.0, 0.70, 0.65, 0.0, 0.0, None, 0.2, False),
    ([-1.6, -1.6, -1.5], [0.7, 0.6, 0.4], 0.3, 0.5, 1.7, 1.9, 0.0, 0.0, 0.50, 0.60, 0.0, 0.0, None, 0.2, False),
    # Black and tan (MinPin / Yorkshire)
    ([-1.0, -1.1, -1.2], [0.5, 0.4, 0.2], 0.5, 0.5, 1.6, 1.8, 0.0, 0.0, 0.45, 0.60, 0.0, 0.0, [1.1, 0.3, -0.6], 0.25, False),
    ([0.7, 0.3, -0.3], [0.2, 0.3, 0.2], 0.8, 0.5, 1.1, 1.7, 0.0, 0.0, 0.55, 0.55, 16.0, 0.4, [-0.5,-0.5,-0.3], 0.3, False),
    # Golden / brown long ears (EngCocker / Havanese)
    ([0.9, 0.3, -0.5], [-0.2, 0.3, -0.4], 0.6, 0.5, 1.3, 1.7, 0.0, 0.0, 0.55, 0.60, 0.0, 0.0, None, 0.2, True),
    ([1.2, 1.0, 0.8], [-0.3, 0.2, -0.2], 0.7, 0.5, 1.2, 1.6, 0.0, 0.0, 0.60, 0.55, 0.0, 0.0, [0.2, 0.0, -0.2], 0.25, True),
    # Brindle / short-coated bully (AmPitBull / AmBulldog)
    ([0.3, 0.0, -0.3], [-0.4, 0.3, -0.5], 0.6, 0.5, 1.6, 1.7, 0.0, 0.0, 0.55, 0.60, 12.0, 0.4, [1.4, 1.4, 1.4], 0.22, False),
    ([1.3, 1.2, 1.1], [-0.5, 0.3, -0.6], 0.5, 0.5, 1.7, 1.7, 0.0, 0.0, 0.60, 0.60, 0.0, 0.0, [0.4, 0.1, -0.2], 0.3, False),
]

batch2 = [make_natural_blob_scene(*rec) for rec in recipes]

# Batch 3 & 4 (32): wide randomized natural-spectrum scenes with varied colors, scales, spots, masks, and contrasts!
batch3 = []
batch4 = []
for b_idx, batch in [(3, batch3), (4, batch4)]:
    for _ in range(16):
        fg_rgb = rng.uniform(-1.5, 1.5, size=3)
        bg_rgb = rng.uniform(-1.2, 1.2, size=3)
        # Keep colors somewhat natural (bias R >= G >= B or neutral grey)
        if rng.random() < 0.65:
            lum = rng.uniform(-1.4, 1.4)
            warm = rng.uniform(-0.2, 0.8)
            fg_rgb = np.clip([lum + warm*0.5, lum + warm*0.1, lum - warm*0.6], -1.7, 1.7)
        fg_var = rng.uniform(0.3, 1.0)
        bg_var = rng.uniform(0.3, 0.9)
        beta_fg = rng.uniform(1.0, 2.0)
        beta_bg = rng.uniform(1.2, 2.2)
        cx, cy = rng.uniform(-0.2, 0.2, size=2)
        rx, ry = rng.uniform(0.35, 0.75, size=2)
        spot_freq = rng.uniform(8.0, 28.0) if rng.random() < 0.4 else 0.0
        spot_amp = rng.uniform(0.4, 1.1) if spot_freq > 0 else 0.0
        mask2_rgb = rng.uniform(-1.5, 1.5, size=3) if rng.random() < 0.45 else None
        mask2_r = rng.uniform(0.18, 0.35)
        ear_flaps = bool(rng.random() < 0.35)
        batch.append(make_natural_blob_scene(fg_rgb, bg_rgb, fg_var, bg_var, beta_fg, beta_bg,
                                             cx, cy, rx, ry, spot_freq, spot_amp, mask2_rgb, mask2_r, ear_flaps))

for idx, b in [(2, batch2), (3, batch3), (4, batch4)]:
    arr = np.stack([im.reshape(-1) for im in b], axis=0).astype(np.float64)
    assert arr.shape == (16, 12288) and np.max(np.abs(arr)) <= 2.0 + 1e-9
    np.save(f'/work/probes_{idx}.npy', arr)
    print(f"Saved /work/probes_{idx}.npy: shape={arr.shape}, min={arr.min():.2f}, max={arr.max():.2f}, std={arr.std():.3f}")
