# WHY: Check (X^T X)^{-1} collinearity in B, test unbiased trunk-channel alignment directly on P = fc2_w @ fc1_w, inspect outliers in fc1_b/fc1_wm regression, and build fixed probe6.npy & probe7.npy.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
P = fc2_w @ fc1_w
P_rc = P - P.mean(axis=1, keepdims=True)

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

print("=== 1. Check (X^T X)^{-1} off-diagonal correlations among classes within each group ===")
X = np.column_stack([np.ones(128), fc2_w.T])
invXtX = np.linalg.inv(X.T @ X)[1:, 1:]
D_inv = np.sqrt(np.diag(invXtX))
corr_inv = invXtX / np.outer(D_inv, D_inv)
for gname, members in groups.items():
    print(f"Group {gname} ({members}) estimation-error corr matrix in B:")
    sub = corr_inv[np.ix_(members, members)]
    for i, c in enumerate(members):
        print(f"  {c:2d}: " + "  ".join(f"{sub[i, j]:+6.3f}" for j in range(4)))

print("\n=== 2. UNBIASED trunk-channel alignment directly on P = fc2_w @ fc1_w (no OLS inversion!) ===")
print("For each non-standout v, take top-10 trunk channels by P[v] (and also by P_rc[v] - max(P_rc[oth_v])):")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    print(f"\n--- Group {gname} (u={u}, mean P[u]={P[u].mean():+.4f}) ---")
    for v in vs:
        other_vs = [x for x in vs if x != v]
        top10 = np.argsort(P[v])[-10:]
        # Channels where v is specifically high among the 3 non-standouts (zero bias on u!)
        spec_score = P_rc[v] - P_rc[other_vs].max(axis=0)
        top10_spec = np.argsort(spec_score)[-10:]
        print(
            f"  {names[v]:14s}: top10 P[v]: P[v]={P[v,top10].mean():+.4f}, P[u]={P[u,top10].mean():+.4f} (excess={P[u,top10].mean()-P[u].mean():+.4f}), P[oth_v]={P[other_vs][:,top10].mean():+.4f}"
        )
        print(
            f"                  top10 spec: P_rc[v]={P_rc[v,top10_spec].mean():+.4f}, P_rc[u]={P_rc[u,top10_spec].mean():+.4f}, P_rc[oth_v]={P_rc[other_vs][:,top10_spec].mean():+.4f}"
        )

print("\n=== 3. Check ALL 12 classes symmetrically in fc1_wm ~ fc2_w (per-group separate regressions + ridge) ===")
fc1_wm = fc1_w.mean(axis=1)
for gname, members in groups.items():
    Xg = np.column_stack([np.ones(128), fc2_w[members].T])
    bg, _, _, _ = np.linalg.lstsq(Xg, fc1_wm, rcond=None)
    r2g = 1.0 - np.sum((fc1_wm - Xg @ bg)**2) / np.sum((fc1_wm - fc1_wm.mean())**2)
    bb, _, _, _ = np.linalg.lstsq(Xg, fc1_b, rcond=None)
    r2b = 1.0 - np.sum((fc1_b - Xg @ bb)**2) / np.sum((fc1_b - fc1_b.mean())**2)
    print(f"Group {gname} ({members}) alone: R2_wm={r2g:.4f} coefs={np.round(bg[1:], 4)} | R2_b={r2b:.4f} coefs={np.round(bb[1:], 4)}")

# Also regress fc1_wm on the 3 contrasts D_A, D_B, D_C ONLY!
DA = fc2_w[10] - fc2_w[[0, 1, 3]].mean(axis=0)
DB = fc2_w[7]  - fc2_w[[2, 4, 9]].mean(axis=0)
DC = fc2_w[11] - fc2_w[[5, 6, 8]].mean(axis=0)
XD = np.column_stack([np.ones(128), DA, DB, DC])
bD_wm, _, _, _ = np.linalg.lstsq(XD, fc1_wm, rcond=None)
r2D_wm = 1.0 - np.sum((fc1_wm - XD @ bD_wm)**2) / np.sum((fc1_wm - fc1_wm.mean())**2)
seD_wm = np.sqrt(np.diag((np.sum((fc1_wm - XD @ bD_wm)**2)/(128-4)) * np.linalg.inv(XD.T @ XD)))
bD_b, _, _, _ = np.linalg.lstsq(XD, fc1_b, rcond=None)
r2D_b = 1.0 - np.sum((fc1_b - XD @ bD_b)**2) / np.sum((fc1_b - fc1_b.mean())**2)
seD_b = np.sqrt(np.diag((np.sum((fc1_b - XD @ bD_b)**2)/(128-4)) * np.linalg.inv(XD.T @ XD)))
print("\n=== 4. 3-CONTRAST MODEL: fc1_wm ~ 1 + D_A + D_B + D_C  AND  fc1_b ~ 1 + D_A + D_B + D_C ===")
print(f"R^2(fc1_wm ~ D_A, D_B, D_C) = {r2D_wm:.4f}  (compare full 12-var R^2 = 0.6796!)")
for idx, g in enumerate(["A (D_10)", "B (D_7) ", "C (D_11)"]):
    print(f"  {g}: beta_wm={bD_wm[idx+1]:+.5f} (t={bD_wm[idx+1]/seD_wm[idx+1]:+6.2f}) | beta_b={bD_b[idx+1]:+.4f} (t={bD_b[idx+1]/seD_b[idx+1]:+6.2f})")
print(f"R^2(fc1_b  ~ D_A, D_B, D_C) = {r2D_b:.4f}  (compare full 12-var R^2 = 0.4329!)")

# Also check EACH group's contrast D_g UNCONDITIONALLY with fc1_wm and fc1_b
print("\nUnivariate correlations of D_A, D_B, D_C with fc1_wm and fc1_b:")
for name, D in [("D_A (10 vs 0,1,3)", DA), ("D_B ( 7 vs 2,4,9)", DB), ("D_C (11 vs 5,6,8)", DC)]:
    print(f"  {name}: corr_wm={np.corrcoef(D, fc1_wm)[0,1]:+.4f} | corr_b={np.corrcoef(D, fc1_b)[0,1]:+.4f}")

# Check ALL OTHER 3 possible choices of "standout" in each group just to verify uniqueness!
print("\n=== 5. Check ALL 12 single-breed contrasts D_c = W[c] - mean(W[other 3 in G]) with fc1_wm & fc1_b ===")
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        oth = [x for x in members if x != c]
        Dc = fc2_w[c] - fc2_w[oth].mean(axis=0)
        print(f"  {names[c]:14s}: mean(Dc)={Dc.mean():+.5f} | corr(Dc, fc1_wm)={np.corrcoef(Dc, fc1_wm)[0,1]:+.4f} | corr(Dc, fc1_b)={np.corrcoef(Dc, fc1_b)[0,1]:+.4f}")

# Build probe6.npy (16 extreme breed-targeted & multi-background natural portraits) and probe7.npy (16 multi-scale random/structured patterns up to [-15, 15])
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im]
yy_n = (yy - 31.5) / 31.5
xx_n = (xx - 31.5) / 31.5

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

# Probe 6: 16 diverse textures/scenes specifically probing all 9 non-standout visual niches + negative/opposite colors
p6 = []
# Varied solid + mild texture scenes at natural [-2, 2]
configs6 = [
    # Pure white fur on green grass (GreatPyr / Samoyed)
    (250, 250, 250, 50, 140, 40, 0.2, 0.8),
    # Pure white fur on snow/blue sky (Samoyed)
    (252, 252, 255, 100, 160, 230, 0.2, 0.7),
    # Cream + brown patches high freq (Havanese)
    (230, 210, 180, 90, 65, 45, 0.7, 0.5),
    # White + black patches high freq (Havanese)
    (240, 240, 240, 25, 25, 25, 0.8, 0.6),
    # Pure black shiny coat on white/bright bg (Bombay)
    (10, 10, 12, 235, 230, 220, 0.15, 1.8),
    # Pure black on red/warm couch (Bombay)
    (12, 12, 15, 180, 60, 50, 0.2, 1.6),
    # Plush grey-blue on warm yellow/orange (BritShort)
    (130, 138, 150, 220, 175, 90, 0.3, 1.3),
    # Cream/silver plush cat (BritShort)
    (190, 185, 175, 140, 130, 120, 0.25, 1.2),
    # Pinkish skin wrinkled on dark blanket (Sphynx)
    (225, 175, 170, 35, 35, 50, 0.6, 0.4),
    # Pale peach hairless on white sheet (Sphynx)
    (235, 195, 180, 245, 240, 235, 0.5, 0.5),
    # White + tan spotted short-hair on grass (AmBulldog)
    (242, 240, 235, 80, 135, 55, 0.3, 1.7),
    # White short-hair on dark wood floor (AmBulldog)
    (235, 230, 220, 95, 60, 35, 0.25, 1.6),
    # Red-fawn short-hair on grass (PitBull / Boxer)
    (195, 125, 65, 85, 140, 60, 0.25, 1.6),
    # Brindle brown-black stripes on grass (PitBull / Boxer)
    (120, 80, 45, 90, 135, 65, 0.65, 1.0),
    # Rich tan + black mask + white chest (Boxer)
    (185, 115, 55, 110, 145, 80, 0.3, 1.5),
    # High-contrast black-and-white dalmatian/checker spots
    (240, 240, 240, 15, 15, 15, 1.2, 1.2),
]
for i, (r1, g1, b1, r2, g2, b2, amp, alpha) in enumerate(configs6):
    mask = ((xx_n / 0.5)**2 + (yy_n / 0.5)**2) < 1.0
    fg = rgb_std(r1, g1, b1) + amp * pink(700 + i, alpha)
    bg = rgb_std(r2, g2, b2) + 0.3 * pink(750 + i, 1.5)
    im = np.where(mask[None], fg, bg)
    p6.append(np.clip(im, -2.0, 2.0).reshape(-1))
np.save("/work/probe6.npy", np.stack(p6).astype(np.float64))

# Probe 7: 16 diverse random/extreme probes (including random RGB channels, high scales [-10, 10], negative/positive constant images)
p7 = []
rng7 = np.random.default_rng(12345)
# 6 constant color extremes in [-2, 2]
for col in [(0,0,0), (255,255,255), (255,0,0), (0,255,0), (0,0,255), (255,200,180)]:
    p7.append(np.broadcast_to(rgb_std(*col), (3, H, W_im)).copy().reshape(-1))
# 6 random pink/white noise at varied scales (0.5, 1.0, 2.0, 4.0, 8.0, 15.0)
for i, sc in enumerate([0.5, 1.0, 2.0, 4.0, 8.0, 15.0]):
    im = pink(800 + i, 1.0) * sc
    p7.append(np.clip(im, -20.0, 20.0).reshape(-1))
# 4 pure i.i.d. Gaussian noise at scales 0.5, 1.5, 4.0, 10.0
for sc in [0.5, 1.5, 4.0, 10.0]:
    im = rng7.standard_normal((3, H, W_im)) * sc
    p7.append(np.clip(im, -20.0, 20.0).reshape(-1))
np.save("/work/probe7.npy", np.stack(p7).astype(np.float64))
print("\nSaved probe6.npy and probe7.npy.")
