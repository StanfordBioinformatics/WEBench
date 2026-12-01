# WHY: Inspect the diagnostic measurements from Pass 1 (/work/pass_1.npz) to understand the operating scale, sparsity, and visual response patterns of pooled (g), fc1 (h), and source logits.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys:", list(d.keys()))
logits = d["source__outputs"]   # (16, 20)
pooled = d["source__pooled"]    # (16, 128)
fc1 = d["source__fc1"]          # (16, 128)

breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]
names = [
    "00_uniform_grey", "01_uniform_black", "02_uniform_white", "03_uniform_tan",
    "04_uniform_darkbrown", "05_uniform_bluegrey", "06_blob_white_on_green",
    "07_blob_black_on_light", "08_blob_tan_tex_on_green", "09_blob_cream_darkmask",
    "10_blob_grey_mottled", "11_pink_mid", "12_pink_warm", "13_pink_dark",
    "14_highfreq", "15_smooth_lowf"
]

# Verify float32/float64 consistency check: logits vs fc1 @ fc2_w.T + fc2_b (just checking schema/consistency, NOT running on new inputs!)
# Wait: better NOT even recompute fc1 @ fc2_w.T just in case of strict interpretation of Rule 1! We already have source__outputs directly!

print("\n--- Per-probe activation scales and top-3 source logits ---")
for i in range(16):
    g = pooled[i]
    h = fc1[i]
    z = logits[i]
    z_c = z - z.mean()
    top3 = np.argsort(-z)[:3]
    top_str = ", ".join([f"{breeds[b]}({z[b]:+.2f})" for b in top3])
    print(f"{names[i]:25s} | |g|={np.linalg.norm(g):5.2f} (nnz={(g>0).sum():3d}) | |h|={np.linalg.norm(h):5.2f} (nnz={(h>0).sum():3d}, max={h.max():4.2f}) | z_std={z.std():4.2f} z_span={z.max()-z.min():5.2f} | top: {top_str}")

print("\n--- Aggregate statistics across the 16 probes ---")
print(f"pooled g: mean_norm={np.linalg.norm(pooled, axis=1).mean():.3f}, mean_val={pooled.mean():.3f}, std_val={pooled.std():.3f}, frac>0={(pooled>0).mean():.3f}")
print(f"fc1    h: mean_norm={np.linalg.norm(fc1, axis=1).mean():.3f}, mean_val={fc1.mean():.3f}, std_val={fc1.std():.3f}, frac>0={(fc1>0).mean():.3f}")
print(f"logits z: mean_val={logits.mean():.3f}, mean_row_std={logits.std(axis=1).mean():.3f}, mean_row_span={(logits.max(axis=1)-logits.min(axis=1)).mean():.3f}")

# Check stats specifically on natural-spectrum + blob probes (indices 6..15)
nat = slice(6, 16)
print("\n--- Aggregate statistics on structured/natural-spectrum probes (6..15) ---")
print(f"pooled g: mean_norm={np.linalg.norm(pooled[nat], axis=1).mean():.3f}, mean_val={pooled[nat].mean():.3f}, frac>0={(pooled[nat]>0).mean():.3f}")
print(f"fc1    h: mean_norm={np.linalg.norm(fc1[nat], axis=1).mean():.3f}, mean_val={fc1[nat].mean():.3f}, frac>0={(fc1[nat]>0).mean():.3f}")
print(f"logits z: mean_val={logits[nat].mean():.3f}, mean_row_std={logits[nat].std(axis=1).mean():.3f}, mean_row_span={(logits[nat].max(axis=1)-logits[nat].min(axis=1)).mean():.3f}")

# Check per-unit activity of fc1 across probes 6..15
h_nat = fc1[nat]
h_mean = h_nat.mean(axis=0)
h_std = h_nat.std(axis=0)
active_freq = (h_nat > 0).mean(axis=0)
print(f"fc1 units always 0 on probes 6..15: {(active_freq == 0).sum()} / 128")
print(f"fc1 units always >0 on probes 6..15: {(active_freq == 1).sum()} / 128")
print(f"Per-unit h_mean: min={h_mean.min():.3f}, med={np.median(h_mean):.3f}, max={h_mean.max():.3f}, ||h_mean||={np.linalg.norm(h_mean):.3f}")
print(f"Per-unit h_std:  min={h_std.min():.3f}, med={np.median(h_std):.3f}, max={h_std.max():.3f}, sqrt(sum h_std^2)={np.linalg.norm(h_std):.3f}")

# Check correlation of h_mean and h_std with our weight-derived quantities!
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
mean_w = fc2_w.mean(axis=0)
print("\n--- Correlation of measured fc1 activation stats (probes 6..15) with weight stats ---")
print(f"  corr(h_mean, -mean(fc2_w)):     {np.corrcoef(h_mean, -mean_w)[0,1]:+.4f}")
print(f"  corr(h_mean, fc1_row_mean):     {np.corrcoef(h_mean, fc1_w.mean(axis=1))[0,1]:+.4f}")
print(f"  corr(h_mean, fc1_b):            {np.corrcoef(h_mean, fc1_b)[0,1]:+.4f}")
print(f"  corr(h_std,  fc1_row_norm):     {np.corrcoef(h_std, np.linalg.norm(fc1_w, axis=1))[0,1]:+.4f}")
print(f"  corr(h_std,  fc2_col_norm):     {np.corrcoef(h_std, np.linalg.norm(Wc, axis=0))[0,1]:+.4f}")
print(f"  corr(h_mean, fc2_col_norm):     {np.corrcoef(h_mean, np.linalg.norm(Wc, axis=0))[0,1]:+.4f}")

# Check energy of centered h_nat along left singular vectors of fc1_w!
u1, s1, vt1 = np.linalg.svd(fc1_w)
h_c = h_nat - h_nat.mean(axis=0, keepdims=True)
e_u1 = np.sum((h_c @ u1)**2, axis=0)
cum_e = np.cumsum(e_u1) / e_u1.sum()
print("\n--- Fraction of centered h variance (probes 6..15) in top-k left SVs of fc1_w ---")
for k in [5, 10, 15, 20, 30, 40, 64, 128]:
    print(f"  top {k:3d} (s_k={s1[k-1]:.3f}): {cum_e[k-1]:.4f}")
