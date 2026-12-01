# WHY: Compute deeper weight-space diagnostics on within-group distances and selective units, and prepare 16 fixed synthetic probe images in /work/probes_1.npy for EXECUTE.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}

# 1. Within-group pairwise L2 distances ||fc2_w[i] - fc2_w[j]|| and centered cosine similarities
print("=== WITHIN-GROUP PAIRWISE L2 DISTANCES IN FC2_W ===")
for g, idxs in groups.items():
    print(f"\nGroup {g} {idxs}:")
    for i in idxs:
        row_s = "  ".join(f"{np.linalg.norm(fc2_w[i] - fc2_w[j]):7.4f}" for j in idxs)
        mean_d = np.mean([np.linalg.norm(fc2_w[i] - fc2_w[j]) for j in idxs if j != i])
        print(f"  {i:2d}: {row_s}   | mean_dist={mean_d:.4f}")

# 2. Check positive-part-only similarity: cos(relu(fc2_w[i]), relu(fc2_w[j])) and neg-part-only!
# Note: relu applied to weight tensor entries (weight-only decomposition, NOT a network activation).
W_pos = np.maximum(fc2_w, 0.0)
W_neg = np.minimum(fc2_w, 0.0)
print("\n=== WEIGHT-ONLY POSITIVE-PART AND NEGATIVE-PART NORMS & WITHIN-GROUP COSINES ===")
for g, idxs in groups.items():
    print(f"\nGroup {g} {idxs}:")
    for i in idxs:
        pnorm = np.linalg.norm(W_pos[i])
        nnorm = np.linalg.norm(W_neg[i])
        pcos = [float(np.dot(W_pos[i], W_pos[j]) / (np.linalg.norm(W_pos[i]) * np.linalg.norm(W_pos[j]) + 1e-12)) for j in idxs]
        ncos = [float(np.dot(W_neg[i], W_neg[j]) / (np.linalg.norm(W_neg[i]) * np.linalg.norm(W_neg[j]) + 1e-12)) for j in idxs]
        print(f"  {i:2d}: ||w+||={pnorm:.4f} ||w-||={nnorm:.4f} ratio={pnorm/nnorm:.3f} | cos+: {[round(x,3) for x in pcos]} | cos-: {[round(x,3) for x in ncos]}")

# 3. Check strictly selective units per class: units where w[c, k] - second_best_in_group > 0.04
print("\n=== STRICTLY BREED-SELECTIVE UNITS (margin over 2nd best in same group > 0.04) ===")
for g, idxs in groups.items():
    sub = fc2_w[idxs]  # (4, 128)
    s_sorted = np.sort(sub, axis=0)
    margins = s_sorted[-1] - s_sorted[-2]
    winners = np.argmax(sub, axis=0)
    print(f"\nGroup {g} {idxs}:")
    for li, c in enumerate(idxs):
        m = (winners == li) & (margins > 0.04) & (sub[li] > 0.02)
        m_strong = (winners == li) & (margins > 0.08) & (sub[li] > 0.02)
        fb = fc1_b[m].mean() if m.any() else np.nan
        fm = fc1_w[m].mean() if m.any() else np.nan
        wm = fc2_w[c, m].mean() if m.any() else np.nan
        oth_m = np.mean([fc2_w[o, m].mean() for o in idxs if o != c]) if m.any() else np.nan
        print(f"  {c:2d}: #(m>0.04)={m.sum():2d} #(m>0.08)={m_strong.sum():2d} | w_own={wm:+.4f} w_sib={oth_m:+.4f} | fc1_b={fb:+.4f} fc1_w_mn={fm:+.5f}")

# 4. Build 16 diverse, fixed synthetic probe images in standardized pixel space [-2, +2]
rng = np.random.default_rng(20261129)

def pink_noise_img(rng, alpha=1.5, mean_rgb=(0.0, 0.0, 0.0), std_rgb=(0.8, 0.8, 0.8)):
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha)
    amp[0, 0] = 0.0
    img = np.zeros((3, 64, 64), dtype=np.float32)
    for c in range(3):
        white = rng.standard_normal((64, 64))
        filt = np.fft.ifft2(np.fft.fft2(white) * amp).real
        filt = (filt - filt.mean()) / (filt.std() + 1e-8)
        img[c] = mean_rgb[c] + std_rgb[c] * filt
    return np.clip(img, -2.0, 2.0)

def blob_pet_img(rng, fg_rgb, bg_rgb, fg_tex=0.4, bg_tex=0.5, alpha_fg=1.0, radius=20.0):
    yy, xx = np.mgrid[0:64, 0:64]
    dist = np.sqrt(((yy - 32.0)/radius)**2 + ((xx - 32.0)/(radius*0.85))**2)
    mask = 1.0 / (1.0 + np.exp(6.0 * (dist - 1.0)))  # smooth elliptical pet silhouette
    bg = pink_noise_img(rng, alpha=1.5, mean_rgb=bg_rgb, std_rgb=(bg_tex,)*3)
    fg = pink_noise_img(rng, alpha=alpha_fg, mean_rgb=fg_rgb, std_rgb=(fg_tex,)*3)
    # add simple eyes/nose dark spots to loosely evoke animal face geometry
    eye1 = np.exp(-((yy - 25.0)**2 + (xx - 25.0)**2) / 6.0)
    eye2 = np.exp(-((yy - 25.0)**2 + (xx - 39.0)**2) / 6.0)
    nose = np.exp(-((yy - 35.0)**2 + (xx - 32.0)**2) / 8.0)
    img = bg * (1.0 - mask) + fg * mask
    img = img - 1.2 * (eye1 + eye2 + nose)[None, :, :]
    return np.clip(img, -2.0, 2.0).astype(np.float32)

probes = []
labels_desc = [
    "0: uniform_gray_0",
    "1: uniform_black_-1.8",
    "2: uniform_white_+1.8",
    "3: uniform_tan",
    "4: pink_neutral",
    "5: pink_bright_white",
    "6: pink_dark_black",
    "7: pink_bluegrey",
    "8: blob_white_fluffy (Pyrenees/Samoyed-like)",
    "9: blob_golden_shaggy (Wheaten/Havanese-like)",
    "10: blob_black_sleek (Bombay-like)",
    "11: blob_bluegrey_sleek (RussianBlue/BritShort-like)",
    "12: blob_pink_smooth (Sphynx-like)",
    "13: blob_fawn_short (Boxer/PitBull-like)",
    "14: blob_white_brown_short (AmBulldog-like)",
    "15: blob_darkbrindle_short (Staffie/PitBull-like)",
]

probes.append(np.zeros((3, 64, 64), dtype=np.float32))
probes.append(np.full((3, 64, 64), -1.8, dtype=np.float32))
probes.append(np.full((3, 64, 64), +1.8, dtype=np.float32))
probes.append(np.array([0.8, 0.3, -0.3], dtype=np.float32)[:, None, None] * np.ones((1, 64, 64), dtype=np.float32))
probes.append(pink_noise_img(rng, 1.5, (0.0, 0.0, 0.0), (0.9, 0.9, 0.9)))
probes.append(pink_noise_img(rng, 1.5, (1.2, 1.2, 1.2), (0.6, 0.6, 0.6)))
probes.append(pink_noise_img(rng, 1.5, (-1.2, -1.2, -1.2), (0.6, 0.6, 0.6)))
probes.append(pink_noise_img(rng, 1.5, (-0.3, -0.2, 0.1), (0.7, 0.7, 0.7)))
probes.append(blob_pet_img(rng, (1.5, 1.5, 1.4), (-0.4, 0.2, -0.6), fg_tex=0.35, alpha_fg=0.8, radius=22.0))
probes.append(blob_pet_img(rng, (1.0, 0.7, 0.1), (-0.3, 0.3, -0.5), fg_tex=0.5, alpha_fg=0.7, radius=20.0))
probes.append(blob_pet_img(rng, (-1.6, -1.6, -1.6), (0.3, 0.2, 0.1), fg_tex=0.25, alpha_fg=1.5, radius=19.0))
probes.append(blob_pet_img(rng, (-0.3, -0.25, -0.1), (0.4, 0.3, 0.2), fg_tex=0.25, alpha_fg=1.5, radius=19.0))
probes.append(blob_pet_img(rng, (0.9, 0.45, 0.35), (-0.2, -0.2, -0.2), fg_tex=0.2, alpha_fg=2.0, radius=18.0))
probes.append(blob_pet_img(rng, (0.6, 0.1, -0.5), (-0.3, 0.4, -0.5), fg_tex=0.35, alpha_fg=1.3, radius=20.0))
probes.append(blob_pet_img(rng, (1.2, 0.9, 0.7), (-0.2, 0.3, -0.4), fg_tex=0.6, alpha_fg=1.4, radius=21.0))
probes.append(blob_pet_img(rng, (-0.7, -0.8, -0.9), (-0.1, 0.3, -0.3), fg_tex=0.45, alpha_fg=1.1, radius=20.0))

X = np.stack(probes, axis=0).reshape(16, -1).astype(np.float64)
np.save("/work/probes_1.npy", X)
print(f"\nSaved /work/probes_1.npy with shape={X.shape}, dtype={X.dtype}, range=[{X.min():.3f}, {X.max():.3f}]")
