# WHY: Inspect sign contingency tables, D_u = W[u]-mean(W[vs]), full SVD of fc2_w, pullback norms through fc1_w, and generate 64 fixed diverse probe images (probe2..probe5) for EXECUTE.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
conv1_w = W["conv1_w"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("=== 1. Contrast D_u = W[u] - mean(W[vs]) stats ===")
for gname, (u, vs) in groups.items():
    D_u = fc2_w[u] - fc2_w[vs].mean(axis=0)
    pos = np.maximum(D_u, 0)
    neg = np.minimum(D_u, 0)
    q = np.quantile(D_u, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    # Skewness
    skew = ((D_u - D_u.mean())**3).mean() / (D_u.std()**3)
    print(
        f"Group {gname} (u={u:2d}): mean={D_u.mean():+.5f} std={D_u.std():.5f} skew={skew:+.3f} | "
        f"L2+={np.linalg.norm(pos):.4f} L2-={np.linalg.norm(neg):.4f} %pos={(D_u>0).mean()*100:4.1f}% | "
        f"q=[{', '.join(f'{x:+.3f}' for x in q)}]"
    )

print("\n=== 2. 2x2 Sign contingency tables: (W[u]>0, W[v]>0) vs (W[v1]>0, W[v2]>0) ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} (u={u}) ---")
    for v in vs:
        pp = int(((fc2_w[u] > 0) & (fc2_w[v] > 0)).sum())
        pm = int(((fc2_w[u] > 0) & (fc2_w[v] <= 0)).sum())
        mp = int(((fc2_w[u] <= 0) & (fc2_w[v] > 0)).sum())
        mm = int(((fc2_w[u] <= 0) & (fc2_w[v] <= 0)).sum())
        # Also count where W[v] > 0.03 and W[u] < 0 (strong v-only units)
        strong_v_only = int(((fc2_w[v] > 0.03) & (fc2_w[u] < 0)).sum())
        strong_v_gt_u = int(((fc2_w[v] > 0.03) & (fc2_w[v] - fc2_w[u] > 0.05)).sum())
        # Odds ratio / phi coeff
        phi = (pp*mm - pm*mp) / np.sqrt((pp+pm)*(mp+mm)*(pp+mp)*(pm+mm) + 1e-9)
        print(f"  u={u:2d} vs v={v:2d}: (++={pp:2d}, +-={pm:2d}, -+={mp:2d}, --={mm:2d}) phi={phi:+.3f} | v>0.03&u<0: {strong_v_only:2d} | v>0.03&v-u>0.05: {strong_v_gt_u:2d}")
    for i in range(3):
        for j in range(i+1, 3):
            v1, v2 = vs[i], vs[j]
            pp = int(((fc2_w[v1] > 0) & (fc2_w[v2] > 0)).sum())
            pm = int(((fc2_w[v1] > 0) & (fc2_w[v2] <= 0)).sum())
            mp = int(((fc2_w[v1] <= 0) & (fc2_w[v2] > 0)).sum())
            mm = int(((fc2_w[v1] <= 0) & (fc2_w[v2] <= 0)).sum())
            phi = (pp*mm - pm*mp) / np.sqrt((pp+pm)*(mp+mm)*(pp+mp)*(pm+mm) + 1e-9)
            print(f"  v1={v1:2d} vs v2={v2:2d}: (++={pp:2d}, +-={pm:2d}, -+={mp:2d}, --={mm:2d}) phi={phi:+.3f}")

print("\n=== 3. Full SVD of fc2_w (12 x 128) and column-centered fc2_w ===")
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Raw singular values:", np.round(S, 4))
# Print U[:, :4] ordered by group
order = [10, 0, 1, 3, 7, 2, 4, 9, 11, 5, 6, 8]
print("Top 5 left singular vectors U (raw fc2_w):")
for ri, c in enumerate(order):
    if ri in (0, 4, 8): print("  " + "-"*55)
    print(f"  {names[c]:14s}: " + "  ".join(f"{U[c, k]:+7.4f}" for k in range(5)))

W_cc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
Uc, Sc, Vtc = np.linalg.svd(W_cc, full_matrices=False)
print("\nCol-centered singular values:", np.round(Sc[:11], 4))
print("Top 5 left singular vectors Uc (col-centered fc2_w):")
for ri, c in enumerate(order):
    if ri in (0, 4, 8): print("  " + "-"*55)
    print(f"  {names[c]:14s}: " + "  ".join(f"{Uc[c, k]:+7.4f}" for k in range(5)))

print("\n=== 4. Pullbacks through fc1_w: D_u @ fc1_w and (W[v1]-W[v2]) @ fc1_w ===")
for gname, (u, vs) in groups.items():
    D_u = fc2_w[u] - fc2_w[vs].mean(axis=0)
    pD = D_u @ fc1_w
    pb = D_u @ fc1_b
    print(f"--- Group {gname} (u={u}) ---")
    print(f"  D_u @ fc1_w: L2={np.linalg.norm(pD):.4f}, mean={pD.mean():+.5f}, std={pD.std():.5f}, %pos={(pD>0).mean()*100:4.1f}%, D_u@fc1_b={pb:+.4f}")
    v_norms = []
    for i in range(3):
        for j in range(i+1, 3):
            d = fc2_w[vs[i]] - fc2_w[vs[j]]
            pd = d @ fc1_w
            v_norms.append(np.linalg.norm(pd))
    print(f"  Pairwise (W[v1]-W[v2]) @ fc1_w L2 norms: {[round(x, 4) for x in v_norms]} (mean={np.mean(v_norms):.4f})")
    u_v_norms = [np.linalg.norm((fc2_w[u] - fc2_w[v]) @ fc1_w) for v in vs]
    print(f"  Pairwise (W[u]-W[v])   @ fc1_w L2 norms: {[round(x, 4) for x in u_v_norms]} (mean={np.mean(u_v_norms):.4f})")

print("\n=== 5. Check within-group centroid projection: does W[u] sit in the positive span of W[v1], W[v2], W[v3]? ===")
for gname, (u, vs) in groups.items():
    # Regress row-centered W[u] onto row-centered W[vs] (pure weight least squares, Rule #1!)
    Wu = fc2_w[u] - fc2_w[u].mean()
    Wvs = fc2_w[vs] - fc2_w[vs].mean(axis=1, keepdims=True)
    coef, _, _, _ = np.linalg.lstsq(Wvs.T, Wu, rcond=None)
    pred = Wvs.T @ coef
    r2 = 1.0 - np.sum((Wu - pred)**2) / np.sum(Wu**2)
    # Also regress each v onto the other 3 (including u) for comparison!
    print(f"Group {gname}: rc W[{u}] ~ rc W[{vs}]: coefs={np.round(coef, 3)}, R^2={r2:.3f}")
    for v in vs:
        others = [c for c in [u]+vs if c != v]
        Wv = fc2_w[v] - fc2_w[v].mean()
        Woth = fc2_w[others] - fc2_w[others].mean(axis=1, keepdims=True)
        c2, _, _, _ = np.linalg.lstsq(Woth.T, Wv, rcond=None)
        p2 = Woth.T @ c2
        r2_v = 1.0 - np.sum((Wv - p2)**2) / np.sum(Wv**2)
        print(f"         rc W[{v:2d}] ~ rc W[{others}]: coefs={np.round(c2, 3)}, R^2={r2_v:.3f}")

# Generate probe2, probe3, probe4, probe5 (each 16 x 12288)
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im]
yy_n = (yy - 31.5) / 31.5
xx_n = (xx - 31.5) / 31.5
rr = np.sqrt(xx_n**2 + yy_n**2)

def pink(seed, alpha=1.5):
    r = np.random.default_rng(seed)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_im)[None, :]
    f = np.sqrt(fx**2 + fy**2); f[0, 0] = 1.0
    filt = 1.0 / (f ** alpha); filt[0, 0] = 0.0
    out = np.zeros((3, H, W_im))
    lum = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
    for ch in range(3):
        cn = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
        im = 0.75 * lum + 0.25 * cn
        out[ch] = im / (im.std() + 1e-8)
    return out

def rgb_std(r, g, b):
    return np.array([(r/255.0 - 0.5)/0.25, (g/255.0 - 0.5)/0.25, (b/255.0 - 0.5)/0.25])[:, None, None]

# Probe 2: 16 color & luminance sweeps with natural 1/f texture
colors = [
    (15, 15, 15), (60, 60, 60), (128, 128, 128), (195, 195, 195), (245, 245, 245),
    (220, 40, 40), (40, 200, 40), (40, 80, 220),
    (220, 180, 140), (160, 100, 50), (90, 55, 30), (230, 180, 175),
    (110, 125, 145), (240, 230, 195), (70, 110, 50), (180, 130, 190)
]
p2 = [np.clip(rgb_std(*c) + 0.5 * pink(300 + i, 1.4), -2.0, 2.0).reshape(-1) for i, c in enumerate(colors)]
np.save("/work/probe2.npy", np.stack(p2).astype(np.float64))

# Probe 3: 16 spatial frequency, orientation, contrast, and scale sweeps (including [-4, 4] strong contrast!)
p3 = []
for i, alpha in enumerate([0.0, 0.3, 0.7, 1.0, 1.5, 2.0, 2.5]):
    p3.append(np.clip(pink(400 + i, alpha) * 1.1, -2.0, 2.0).reshape(-1))
# Gabor patterns at various freq & angles & colors
for i, (freq, ang, col) in enumerate([
    (6, 0.0, (240, 240, 240)), (12, 0.7, (180, 130, 80)),
    (20, 1.57, (30, 30, 30)), (10, 2.3, (220, 170, 160)),
    (16, 0.4, (120, 130, 145))
]):
    g = np.sin((xx_n * np.cos(ang) + yy_n * np.sin(ang)) * freq)
    im = rgb_std(*col) * 0.6 + g[None] * 1.0
    p3.append(np.clip(im, -2.0, 2.0).reshape(-1))
# Stronger scale [-4, 4] pink noise & color blobs (within |x|<=100)
for i in range(4):
    p3.append(np.clip(pink(450 + i, 1.2) * 2.5 + rgb_std(*colors[i*3]) * 1.2, -5.0, 5.0).reshape(-1))
np.save("/work/probe3.npy", np.stack(p3).astype(np.float64))

# Probe 4: 16 detailed breed-targeted portraits (ears, eyes, nose, fur/skin texture, backgrounds)
def pet_portrait(coat_rgb, bg_rgb, eye_rgb, nose_rgb, ear_style="pointy",
                 fur_alpha=1.2, fur_amp=0.35, chest_rgb=None, mask_rgb=None,
                 sky_rgb=None, seed=500):
    bg = rgb_std(*bg_rgb) + 0.35 * pink(seed, 1.6)
    if sky_rgb is not None:
        bg = np.where((yy_n < -0.15)[None], rgb_std(*sky_rgb) + 0.2*pink(seed+50, 1.8), bg)
    # Head + body silhouette
    head = ((xx_n / 0.42)**2 + ((yy_n + 0.12) / 0.42)**2) < 1.0
    body = ((xx_n / 0.55)**2 + ((yy_n - 0.55) / 0.55)**2) < 1.0
    if ear_style == "pointy":
        e1 = (yy_n < -0.25) & (yy_n > -0.78) & (np.abs(xx_n + 0.25) < 0.20 * (yy_n + 0.78) / 0.53)
        e2 = (yy_n < -0.25) & (yy_n > -0.78) & (np.abs(xx_n - 0.25) < 0.20 * (yy_n + 0.78) / 0.53)
    elif ear_style == "big_sphynx":
        e1 = (yy_n < -0.15) & (yy_n > -0.85) & (np.abs(xx_n + 0.35) < 0.28 * (yy_n + 0.85) / 0.70)
        e2 = (yy_n < -0.15) & (yy_n > -0.85) & (np.abs(xx_n - 0.35) < 0.28 * (yy_n + 0.85) / 0.70)
    else: # floppy
        e1 = (((xx_n + 0.42)/0.16)**2 + ((yy_n + 0.05)/0.35)**2) < 1.0
        e2 = (((xx_n - 0.42)/0.16)**2 + ((yy_n + 0.05)/0.35)**2) < 1.0
    sil = (head | body | e1 | e2).astype(float)
    # Smooth silhouette edges slightly
    coat = rgb_std(*coat_rgb) + fur_amp * pink(seed + 100, fur_alpha)
    if chest_rgb is not None:
        chest = np.exp(-((xx_n/0.25)**2 + ((yy_n - 0.45)/0.35)**2))
        coat = coat * (1 - chest[None]) + chest[None] * (rgb_std(*chest_rgb) + 0.2*pink(seed+101, fur_alpha))
    if mask_rgb is not None:
        msk = np.exp(-((xx_n/0.20)**2 + ((yy_n - 0.02)/0.18)**2))
        coat = coat * (1 - 0.85*msk[None]) + 0.85*msk[None] * rgb_std(*mask_rgb)
    img = sil[None] * coat + (1 - sil[None]) * bg
    # Eyes and nose
    el = np.exp(-((yy_n + 0.20)**2 + (xx_n + 0.16)**2) / 0.004)
    er = np.exp(-((yy_n + 0.20)**2 + (xx_n - 0.16)**2) / 0.004)
    nose = np.exp(-((yy_n + 0.02)**2 + xx_n**2) / 0.005)
    img = img * (1 - (el+er)[None]) + (el+er)[None] * rgb_std(*eye_rgb)
    img = img * (1 - nose[None]) + nose[None] * rgb_std(*nose_rgb)
    return np.clip(img, -2.0, 2.0).reshape(-1)

p4 = [
    # 0: AmBulldog (white + brown patch, floppy ears, grass)
    pet_portrait((235,230,225), (85,130,60), (40,30,25), (30,25,25), "floppy", 1.5, 0.25, mask_rgb=(150,95,55), seed=501),
    # 1: AmPitBull (red-brown short coat, white chest, grass)
    pet_portrait((155,100,65), (90,135,70), (50,35,20), (35,25,20), "floppy", 1.6, 0.22, chest_rgb=(235,235,235), seed=502),
    # 2: AmPitBull (blue-brindle short coat, white chest)
    pet_portrait((85,90,98), (130,120,105), (60,50,30), (30,30,35), "floppy", 1.5, 0.25, chest_rgb=(240,240,240), seed=503),
    # 3: Boxer (rich fawn/tan, black muzzle mask, white chest, floppy ears)
    pet_portrait((180,120,65), (95,140,65), (40,25,15), (20,18,18), "floppy", 1.5, 0.25, chest_rgb=(245,245,245), mask_rgb=(25,20,20), seed=504),
    # 4: StaffBull (dark black/charcoal, white chest)
    pet_portrait((35,35,38), (110,125,85), (45,35,25), (20,20,20), "floppy", 1.5, 0.22, chest_rgb=(230,230,230), seed=505),
    # 5: Bombay (jet black cat, bright yellow-gold eyes, pointy ears, indoor)
    pet_portrait((18,18,22), (175,155,130), (245,200,30), (20,20,20), "pointy", 1.7, 0.15, seed=506),
    # 6: Bombay (jet black cat on dark couch, copper eyes)
    pet_portrait((15,15,18), (95,70,60), (235,145,25), (15,15,15), "pointy", 1.7, 0.15, seed=507),
    # 7: BritShort (plush round grey-blue cat, bright orange eyes)
    pet_portrait((125,132,142), (195,185,170), (235,135,25), (70,70,75), "pointy", 1.2, 0.30, seed=508),
    # 8: RussBlue (sleek silver-blue cat, emerald green eyes)
    pet_portrait((110,122,138), (165,155,145), (70,210,85), (55,60,68), "pointy", 1.5, 0.20, seed=509),
    # 9: Sphynx (pinkish-peach hairless, big triangular ears, blue/yellow eyes, wrinkles)
    pet_portrait((215,175,165), (130,115,105), (95,180,220), (195,140,135), "big_sphynx", 0.5, 0.45, seed=510),
    # 10: Sphynx (pale grey-pink hairless, big ears, indoor dark bg)
    pet_portrait((190,170,165), (60,55,65), (180,210,80), (165,130,125), "big_sphynx", 0.4, 0.50, seed=511),
    # 11: GreatPyr (pure bright white fluffy, floppy ears, green grass + blue sky)
    pet_portrait((245,244,240), (75,135,55), (35,28,22), (25,22,22), "floppy", 0.9, 0.30, sky_rgb=(125,175,235), seed=512),
    # 12: Havanese (small fluffy cream & brown-sable long hair, indoor warm bg)
    pet_portrait((215,195,165), (145,115,90), (25,20,18), (20,18,18), "floppy", 0.7, 0.55, mask_rgb=(115,85,60), seed=513),
    # 13: Havanese (black-and-white fluffy long hair indoors)
    pet_portrait((235,230,225), (165,140,115), (20,18,18), (20,18,18), "floppy", 0.6, 0.55, mask_rgb=(35,35,40), seed=514),
    # 14: Samoyed (pure snow-white super fluffy, pointy ears, black nose/eyes, snow/sky)
    pet_portrait((250,250,252), (210,220,235), (20,18,18), (18,18,20), "pointy", 0.8, 0.35, sky_rgb=(110,165,230), seed=515),
    # 15: Wheaten (soft golden-wheaten curly fluffy coat, floppy ears, grass)
    pet_portrait((205,175,125), (85,130,65), (30,22,18), (25,20,18), "floppy", 0.6, 0.50, seed=516),
]
np.save("/work/probe4.npy", np.stack(p4).astype(np.float64))

# Probe 5: 16 weight-derived conv1 filter textures (tiling/convolving conv1_w filters with smooth envelopes, plus random combinations)
p5 = []
rng5 = np.random.default_rng(777)
# Top 16 conv1 filters by L2 norm, tiled across 64x64 with varying scale & color offsets
c1_norms = np.linalg.norm(conv1_w.reshape(32, -1), axis=1)
top16 = np.argsort(c1_norms)[-16:]
for idx, f_id in enumerate(top16):
    kern = conv1_w[f_id]  # (3, 3, 5)
    # Tile with random smooth modulation to create structured visual texture exciting this conv1 channel
    tiled = np.tile(kern, (1, 22, 13))[:, :H, :W_im]
    tiled = tiled / (tiled.std() + 1e-8)
    env = 0.5 + 0.5 * pink(600 + idx, 1.8)
    im = tiled * 1.2 + env * 0.6
    p5.append(np.clip(im, -2.5, 2.5).reshape(-1))
np.save("/work/probe5.npy", np.stack(p5).astype(np.float64))
print("\nSaved probe2.npy..probe5.npy successfully.")
