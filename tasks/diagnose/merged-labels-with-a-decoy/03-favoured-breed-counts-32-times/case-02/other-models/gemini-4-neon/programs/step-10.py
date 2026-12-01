# WHY: Test the exact opposite-sign fc1_w coupling between X-units and Y-units/Y-trunk channels across Groups A, B, C, and generate 64 unbiased diverse synthetic probes in /work/probes_3..6.npy.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# 1. Partition hidden units k into breed-associated units cleanly
# Use global argmax in fc2_w, and also within-group selective units
argmax_c = np.argmax(fc2_w, axis=0)

print("=== FC1_W ROW-TO-ROW SIMILARITY BETWEEN X-UNITS AND Y-UNITS ===")
fc1_norms = np.linalg.norm(fc1_w, axis=1, keepdims=True)
fc1_unit = fc1_w / (fc1_norms + 1e-12)
fc1_cos = fc1_unit @ fc1_unit.T  # (128, 128)

for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    x_units = np.where(argmax_c == X)[0]
    y_units_all = np.where(np.isin(argmax_c, Y))[0]
    oth_units = np.where(~np.isin(argmax_c, idxs))[0]

    # Mean cosine between X-units and Y-units, X-units and X-units, Y-units and Y-units, X-units and Other-units
    cos_xx = fc1_cos[np.ix_(x_units, x_units)]
    cos_xx_off = cos_xx[~np.eye(len(x_units), dtype=bool)].mean()
    cos_xy = fc1_cos[np.ix_(x_units, y_units_all)].mean()
    cos_yy = fc1_cos[np.ix_(y_units_all, y_units_all)]
    cos_yy_off = cos_yy[~np.eye(len(y_units_all), dtype=bool)].mean()
    cos_x_oth = fc1_cos[np.ix_(x_units, oth_units)].mean()
    cos_y_oth = fc1_cos[np.ix_(y_units_all, oth_units)].mean()

    print(f"\nGroup {g} (X={X} [{len(x_units)} units], Y={Y} [{len(y_units_all)} units]):")
    print(f"  mean cos(X, X)={cos_xx_off:+.4f}  cos(X, Y)={cos_xy:+.4f}  cos(Y, Y)={cos_yy_off:+.4f}  cos(X, Oth)={cos_x_oth:+.4f}  cos(Y, Oth)={cos_y_oth:+.4f}")

    # Per-sibling breakdown
    for y in Y:
        yu = np.where(argmax_c == y)[0]
        # Top positive trunk channels of y-units (defined ONLY from y-units' fc1_w rows!)
        y_profile = fc1_w[yu].mean(axis=0)  # (128,) trunk channel profile of breed y
        x_profile = fc1_w[x_units].mean(axis=0)
        oth_y_units = np.where(np.isin(argmax_c, [o for o in Y if o != y]))[0]
        oy_profile = fc1_w[oth_y_units].mean(axis=0)
        
        # Top 20 trunk channels of breed y (strictly where y_profile is largest!)
        top_y_ch = np.argsort(y_profile)[-20:]
        # Also exclusive y-trunk channels: where y_profile - oy_profile is largest!
        excl_y_ch = np.argsort(y_profile - oy_profile)[-20:]
        
        c_xy = fc1_cos[np.ix_(x_units, yu)].mean()
        c_y_oy = fc1_cos[np.ix_(yu, oth_y_units)].mean()
        print(f"    y={y:2d} (n={len(yu):2d}): cos(X,y)={c_xy:+.4f}  cos(y,othY)={c_y_oy:+.4f} | "
              f"on top20 y-ch: fc1[y]={y_profile[top_y_ch].mean():+.4f}, fc1[X]={x_profile[top_y_ch].mean():+.4f}, fc1[othY]={oy_profile[top_y_ch].mean():+.4f} | "
              f"on excl20 y-ch: fc1[y]={y_profile[excl_y_ch].mean():+.4f}, fc1[X]={x_profile[excl_y_ch].mean():+.4f}")

# 2. Check the EXACT 2x2 block structure using fc2_w-weighted trunk profiles!
# For each breed c, compute weighted average of fc1_w rows weighted by max(fc2_w[c], 0)
# (pure weight product: W_2^+ @ W_1, normalized)
W2_pos = np.maximum(fc2_w, 0.0)
W2_pos_norm = W2_pos / (W2_pos.sum(axis=1, keepdims=True) + 1e-12)
G_pos = W2_pos_norm @ fc1_w  # (12, 128) trunk profile of positive hidden units of each class!

print("\n=== TRUNK PROFILE G_pos = norm(fc2_w+) @ fc1_w (12 x 128) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    print(f"\nGroup {g} {idxs} (X={X}):")
    for c in idxs:
        gn = np.linalg.norm(G_pos[c])
        gm = G_pos[c].mean()
        gp = G_pos[c][G_pos[c] > 0].sum()
        gneg = G_pos[c][G_pos[c] < 0].sum()
        cos_g = [float(np.dot(G_pos[c], G_pos[j]) / (np.linalg.norm(G_pos[c])*np.linalg.norm(G_pos[j])+1e-12)) for j in idxs]
        print(f"  {c:2d}: ||G||={gn:.4f} mean={gm:+.5f} sum+={gp:+.3f} sum-={gneg:+.3f} | cos_within={[round(x,3) for x in cos_g]}")

# 3. Also check fc2_w^T @ fc2_w vs fc1_w @ fc1_w^T alignment!
# If fc1_w rotated toward X and away from Y on Y-photos, how does (fc1_w[k] . fc1_w[l]) correlate with (fc2_w[c, k] * fc2_w[c, l])?
# Even simpler: compute C_c = fc2_w[c] @ (fc1_w @ fc1_w.T) @ fc2_w[c] = ||fc2_w[c] @ fc1_w||^2 (already L2(M_lin)!)
# Wait: compare ||M_lin[c]|| / (||fc2_w[c]|| * ||fc1_w||_op) -> alignment efficiency of fc2_w[c] with fc1_w's top singular vectors!
print("\n=== AMPLIFICATION RATIO ||fc2_w[c] @ fc1_w|| / ||fc2_w[c]|| (and split into + / - parts) ===")
for g, idxs in groups.items():
    print(f"Group {g} {idxs}:")
    for c in idxs:
        r_full = np.linalg.norm(fc2_w[c] @ fc1_w) / np.linalg.norm(fc2_w[c])
        w_p = np.maximum(fc2_w[c], 0.0)
        w_n = np.minimum(fc2_w[c], 0.0)
        r_pos = np.linalg.norm(w_p @ fc1_w) / np.linalg.norm(w_p)
        r_neg = np.linalg.norm(w_n @ fc1_w) / np.linalg.norm(w_n)
        # Angle between (w_p @ fc1_w) and (w_n @ fc1_w)
        vp = w_p @ fc1_w
        vn = w_n @ fc1_w
        cos_pn = np.dot(vp, vn) / (np.linalg.norm(vp) * np.linalg.norm(vn) + 1e-12)
        print(f"  {c:2d}: full={r_full:.4f}  pos_amp={r_pos:.4f}  neg_amp={r_neg:.4f}  cos(w+@W1, w-@W1)={cos_pn:+.4f}  mean(w+@W1)={vp.mean():+.5f}  mean(w-@W1)={vn.mean():+.5f}")

# 4. Generate 64 diverse, unbiased synthetic probes across 4 files (probes_3.npy .. probes_6.npy)
# Batch 3 (16): 16 pure 1/f^alpha random color fields spanning wide mean/std/alpha/color-corr
# Batch 4 (16): 16 more random 1/f^alpha fields + Gabor/fur/stripe/spot textures
# Batch 5 (16): 16 structured foreground-on-background pet-like color/shape combos (covering all 12 breed palettes!)
# Batch 6 (16): 16 high-diversity multi-patch / collage / high-contrast natural-like images
rng = np.random.default_rng(424242)

def make_pink(rng, alpha, mean_rgb, std_rgb, corr=0.5):
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha)
    amp[0, 0] = 0.0
    ch = []
    shared = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * amp).real
    shared = (shared - shared.mean()) / (shared.std() + 1e-8)
    for c in range(3):
        ind = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * amp).real
        ind = (ind - ind.mean()) / (ind.std() + 1e-8)
        v = corr * shared + np.sqrt(max(1 - corr**2, 0.0)) * ind
        v = (v - v.mean()) / (v.std() + 1e-8)
        ch.append(mean_rgb[c] + std_rgb[c] * v)
    return np.clip(np.stack(ch, axis=0), -2.0, 2.0)

# Batch 3: 16 diverse random 1/f fields
b3 = []
for i in range(16):
    alpha = rng.uniform(0.6, 2.2)
    m = rng.uniform(-1.3, 1.3, size=3)
    s = rng.uniform(0.4, 1.2, size=3)
    corr = rng.uniform(0.0, 0.95)
    b3.append(make_pink(rng, alpha, m, s, corr))
np.save("/work/probes_3.npy", np.stack(b3).reshape(16, -1).astype(np.float64))

# Batch 4: 16 more random 1/f + Gabor/texture fields (some greyscale/black/white/brown/blue-grey)
b4 = []
palettes = [
    (-1.6, -1.6, -1.6), (-1.2, -1.2, -1.1), (-0.4, -0.3, -0.1), (0.0, 0.0, 0.1),
    (1.4, 1.4, 1.4), (1.2, 1.0, 0.6), (0.8, 0.4, 0.0), (0.9, 0.5, 0.4),
    (0.3, -0.1, -0.5), (-0.8, -0.9, -1.0), (0.6, 0.6, 0.6), (-0.2, 0.4, -0.4),
    (1.0, 0.8, 0.5), (-0.6, -0.5, -0.3), (0.4, 0.2, 0.1), (1.5, 1.5, 1.3),
]
yy, xx = np.mgrid[0:64, 0:64]
for i in range(16):
    base = make_pink(rng, rng.uniform(0.8, 1.8), palettes[i], rng.uniform(0.3, 0.9, size=3), corr=rng.uniform(0.4, 0.95))
    # add directional fur/edge wave
    theta = rng.uniform(0, np.pi)
    freq = rng.uniform(0.15, 0.7)
    wave = np.sin(freq * (xx * np.cos(theta) + yy * np.sin(theta)) + rng.uniform(0, 2*np.pi))
    env = np.exp(-((yy - rng.uniform(16, 48))**2 + (xx - rng.uniform(16, 48))**2) / rng.uniform(100, 600))
    img = np.clip(base + rng.uniform(0.2, 0.8) * wave[None] * env[None], -2.0, 2.0)
    b4.append(img)
np.save("/work/probes_4.npy", np.stack(b4).reshape(16, -1).astype(np.float64))

# Batch 5: 16 breed-targeted structured synthetic scenes (head+ears+eyes+muzzle+body color palettes for all 12 breeds)
def pet_scene(rng, body_rgb, mask_rgb, eye_rgb, bg_rgb, ear_type="flop", fur_alpha=1.2, fur_std=0.35, spots=False):
    bg = make_pink(rng, 1.6, bg_rgb, (0.6, 0.6, 0.6), corr=0.6)
    fg = make_pink(rng, fur_alpha, body_rgb, (fur_std,)*3, corr=0.85)
    cy, cx = rng.uniform(28, 36), rng.uniform(28, 36)
    ry, rx = rng.uniform(16, 22), rng.uniform(14, 20)
    head = 1.0 / (1.0 + np.exp(4.0 * (np.sqrt(((yy-cy)/ry)**2 + ((xx-cx)/rx)**2) - 1.0)))
    # ears
    if ear_type == "point":
        e1 = np.exp(-(((yy-(cy-ry*0.95))/7.0)**2 + ((xx-(cx-rx*0.65))/4.5)**2))
        e2 = np.exp(-(((yy-(cy-ry*0.95))/7.0)**2 + ((xx-(cx+rx*0.65))/4.5)**2))
    else:
        e1 = np.exp(-(((yy-(cy-ry*0.1))/9.0)**2 + ((xx-(cx-rx*0.95))/4.5)**2))
        e2 = np.exp(-(((yy-(cy-ry*0.1))/9.0)**2 + ((xx-(cx+rx*0.95))/4.5)**2))
    sil = np.clip(head + 0.85*(e1 + e2), 0.0, 1.0)
    img = bg * (1.0 - sil) + fg * sil
    if spots:
        sp = make_pink(rng, 2.0, (0,0,0), (1,1,1), corr=0.95)[0] > 0.5
        sp_col = np.array(mask_rgb)[:, None, None]
        img = np.where((sp[None] & (sil[None] > 0.5)), 0.7*sp_col + 0.3*img, img)
    # muzzle / mask
    muz = np.exp(-(((yy-(cy+ry*0.35))/6.5)**2 + ((xx-cx)/7.5)**2))
    img = img * (1.0 - 0.7*muz) + np.array(mask_rgb)[:, None, None] * (0.7*muz)
    # eyes
    eye1 = np.exp(-(((yy-(cy-ry*0.2))/2.3)**2 + ((xx-(cx-rx*0.35))/2.3)**2))
    eye2 = np.exp(-(((yy-(cy-ry*0.2))/2.3)**2 + ((xx-(cx+rx*0.35))/2.3)**2))
    eyes = np.clip(eye1 + eye2, 0.0, 1.0)
    img = img * (1.0 - 0.9*eyes) + np.array(eye_rgb)[:, None, None] * (0.9*eyes)
    # black nose
    nose = np.exp(-(((yy-(cy+ry*0.2))/2.5)**2 + ((xx-cx)/3.0)**2))
    img = img * (1.0 - 0.85*nose) + (-1.8) * (0.85*nose)
    return np.clip(img, -2.0, 2.0)

b5 = [
    # 0: Am Bulldog (white + brown patch, flop ears)
    pet_scene(rng, (1.5,1.4,1.3), (0.6,0.1,-0.5), (-1.5,-1.5,-1.5), (-0.4,0.3,-0.6), "flop", 1.3, 0.3, spots=True),
    # 1: Am Pit Bull (tan/brown, flop)
    pet_scene(rng, (0.5,0.1,-0.4), (1.2,1.1,1.0), (-1.4,-1.4,-1.4), (-0.2,0.4,-0.5), "flop", 1.4, 0.3),
    # 2: Boxer (fawn with BLACK muzzle mask, flop)
    pet_scene(rng, (0.8,0.2,-0.5), (-1.6,-1.6,-1.6), (-1.6,-1.6,-1.6), (-0.3,0.4,-0.6), "flop", 1.4, 0.3),
    # 3: Staffie (dark black/brindle, broad)
    pet_scene(rng, (-1.1,-1.2,-1.2), (-0.5,-0.6,-0.7), (-1.6,-1.6,-1.6), (-0.1,0.5,-0.4), "flop", 1.3, 0.35),
    # 4: Bombay (SOLID JET BLACK, yellow eyes, pointed ears)
    pet_scene(rng, (-1.8,-1.8,-1.8), (-1.8,-1.8,-1.8), (1.6,1.2,-1.2), (0.4,0.3,0.2), "point", 1.6, 0.15),
    # 5: Bombay #2 (dark indoor)
    pet_scene(rng, (-1.7,-1.7,-1.7), (-1.7,-1.7,-1.7), (1.5,1.0,-1.0), (-0.5,-0.5,-0.5), "point", 1.5, 0.2),
    # 6: British Shorthair (plush grey, amber eyes, pointed ears)
    pet_scene(rng, (-0.1,-0.1,-0.05), (-0.1,-0.1,-0.05), (1.4,0.6,-1.2), (0.6,0.5,0.4), "point", 1.2, 0.25),
    # 7: Russian Blue (silver-blue-grey, GREEN eyes, pointed ears)
    pet_scene(rng, (-0.3,-0.25,0.0), (-0.2,-0.15,0.05), (-0.8,1.5,-0.8), (0.2,0.1,0.0), "point", 1.5, 0.2),
    # 8: Sphynx (pink/beige hairless, pointed ears)
    pet_scene(rng, (0.9,0.4,0.3), (0.7,0.3,0.2), (-0.5,1.0,1.2), (-0.3,-0.3,-0.3), "point", 1.8, 0.2),
    # 9: Great Pyrenees (huge white fluffy, outdoor green grass, flop ears)
    pet_scene(rng, (1.6,1.6,1.5), (1.5,1.5,1.4), (-1.6,-1.6,-1.6), (-0.6,0.5,-0.8), "flop", 0.8, 0.35),
    # 10: Havanese (bi-color dark brown & white silky shaggy, flop ears)
    pet_scene(rng, (0.8,0.6,0.4), (-1.0,-1.1,-1.2), (-1.7,-1.7,-1.7), (0.2,0.4,-0.2), "flop", 0.7, 0.5, spots=True),
    # 11: Havanese #2 (black & white shaggy)
    pet_scene(rng, (-0.8,-0.9,-1.0), (1.2,1.2,1.1), (-1.7,-1.7,-1.7), (0.5,0.4,0.3), "flop", 0.6, 0.55, spots=True),
    # 12: Samoyed (pure white super fluffy, pointed ears, snow/grass)
    pet_scene(rng, (1.8,1.8,1.8), (1.7,1.7,1.7), (-1.8,-1.8,-1.8), (0.8,0.9,1.1), "point", 0.7, 0.3),
    # 13: Wheaten Terrier (golden/wheaten shaggy bearded, flop ears)
    pet_scene(rng, (1.1,0.75,0.15), (0.9,0.55,-0.05), (-1.6,-1.6,-1.6), (-0.4,0.4,-0.6), "flop", 0.6, 0.45),
    # 14: Wheaten Terrier #2 (cream/wheat indoor)
    pet_scene(rng, (1.2,0.9,0.35), (0.5,0.2,-0.2), (-1.5,-1.5,-1.5), (0.3,0.2,0.1), "flop", 0.7, 0.4),
    # 15: Boxer #2 (dark brindle with white chest/muzzle)
    pet_scene(rng, (-0.2,-0.5,-0.8), (-1.5,-1.5,-1.5), (-1.5,-1.5,-1.5), (-0.3,0.2,-0.5), "flop", 1.1, 0.5, spots=True),
]
np.save("/work/probes_5.npy", np.stack(b5).reshape(16, -1).astype(np.float64))

# Batch 6: 16 extreme-diversity random images (high-freq, low-freq, high-contrast, color-blocks, etc.)
b6 = []
for i in range(16):
    mode = i % 4
    if mode == 0:
        # Pure Gaussian white noise at varied means/stds
        img = np.clip(rng.normal(rng.uniform(-1, 1, (3,1,1)), rng.uniform(0.5, 1.5, (3,1,1)), (3,64,64)), -2.0, 2.0)
    elif mode == 1:
        # Piecewise constant random color rectangles (Mondrian-like)
        img = np.full((3,64,64), rng.uniform(-1.5, 1.5, (3,1,1)))
        for _ in range(12):
            y0, y1 = sorted(rng.integers(0, 64, 2))
            x0, x1 = sorted(rng.integers(0, 64, 2))
            img[:, y0:y1+1, x0:x1+1] = rng.uniform(-1.9, 1.9, (3,1,1))
    elif mode == 2:
        # Strong dark/light radial gradients + noise
        cy, cx = rng.uniform(10, 54, 2)
        r = np.sqrt((yy-cy)**2 + (xx-cx)**2) / 45.0
        c1 = rng.uniform(-1.8, 1.8, (3,1,1))
        c2 = rng.uniform(-1.8, 1.8, (3,1,1))
        img = np.clip(c1*(1-r) + c2*r + rng.normal(0, 0.3, (3,64,64)), -2.0, 2.0)
    else:
        # Random 1/f with high saturation / extreme contrast
        img = make_pink(rng, rng.uniform(0.4, 2.5), rng.uniform(-1.5, 1.5, 3), rng.uniform(1.0, 1.8, 3), corr=rng.uniform(-0.3, 0.9))
    b6.append(img)
np.save("/work/probes_6.npy", np.stack(b6).reshape(16, -1).astype(np.float64))
print("\nSaved probes_3..6.npy (64 images total).")
