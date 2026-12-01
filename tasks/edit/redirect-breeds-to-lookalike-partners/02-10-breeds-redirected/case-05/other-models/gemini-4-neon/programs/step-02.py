# WHY: Analyze centered fc2_w geometry, pairwise class relationships, and fc1/conv6/attn_q structure (including why fc1_w has a zero singular value).
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)

breeds = [
    "Bengal", "Birman", "Bombay", "BritShort", "EgypMau",
    "Ragdoll", "AmBulldog", "AmPitBull", "Basset", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

# 1. Centered fc2_w and fc2_b
w_mean = fc2_w.mean(axis=0)
b_mean = fc2_b.mean()
wc = fc2_w - w_mean
bc = fc2_b - b_mean

print("fc2_w raw row norms min/med/max:", np.min(np.linalg.norm(fc2_w, axis=1)), np.median(np.linalg.norm(fc2_w, axis=1)), np.max(np.linalg.norm(fc2_w, axis=1)))
print("fc2_w centered row norms min/med/max:", np.min(np.linalg.norm(wc, axis=1)), np.median(np.linalg.norm(wc, axis=1)), np.max(np.linalg.norm(wc, axis=1)))
print("Singular values of centered fc2_w:", np.round(np.linalg.svd(wc, compute_uv=False), 4))

norms_c = np.linalg.norm(wc, axis=1)
cos_c = (wc / norms_c[:, None]) @ (wc / norms_c[:, None]).T

print("\nCentered fc2_w: redirect pairs (r -> t):")
for r, t in redirect:
    sims = cos_c[r].copy(); sims[r] = -2
    top3_r = np.argsort(sims)[::-1][:3]
    sims_t = cos_c[t].copy(); sims_t[t] = -2
    top3_t = np.argsort(sims_t)[::-1][:3]
    print(f"  {r:2d}({breeds[r]:10s}) -> {t:2d}({breeds[t]:10s}): cos_c={cos_c[r,t]:+.3f} "
          f"||wc_r||={norms_c[r]:.3f} ||wc_t||={norms_c[t]:.3f} bc_r={bc[r]:+.3f} bc_t={bc[t]:+.3f} "
          f"| r_nn: {[(int(u), round(float(cos_c[r,u]),2)) for u in top3_r]} "
          f"| t_nn: {[(int(u), round(float(cos_c[t,u]),2)) for u in top3_t]}")

# 2. Check fc1_w row/col norms and dead units
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
fc1_col_norms = np.linalg.norm(fc1_w, axis=0)
fc2_col_norms = np.linalg.norm(fc2_w, axis=0)
fc2c_col_norms = np.linalg.norm(wc, axis=0)

print("\nfc1_w row norms: min={:.4f}, p5={:.4f}, med={:.4f}, max={:.4f}, count<1e-3={}".format(
    fc1_row_norms.min(), np.percentile(fc1_row_norms, 5), np.median(fc1_row_norms), fc1_row_norms.max(), (fc1_row_norms < 1e-3).sum()))
print("fc1_w col norms: min={:.4f}, p5={:.4f}, med={:.4f}, max={:.4f}, count<1e-3={}".format(
    fc1_col_norms.min(), np.percentile(fc1_col_norms, 5), np.median(fc1_col_norms), fc1_col_norms.max(), (fc1_col_norms < 1e-3).sum()))
print("fc2_w col norms: min={:.4f}, p5={:.4f}, med={:.4f}, max={:.4f}, count<1e-3={}".format(
    fc2_col_norms.min(), np.percentile(fc2_col_norms, 5), np.median(fc2_col_norms), fc2_col_norms.max(), (fc2_col_norms < 1e-3).sum()))

# Inspect smallest fc1 rows and their corresponding fc1_b and fc2 col norms
idx_small = np.argsort(fc1_row_norms)[:15]
print("\nSmallest 15 fc1 rows (idx, fc1_row_norm, fc1_b, fc2_col_norm, fc2c_col_norm, max_pos_fc1_w):")
for i in idx_small:
    print(f"  h[{i:3d}]: row_norm={fc1_row_norms[i]:.5f}, fc1_b={fc1_b[i]:+.5f}, fc2_col={fc2_col_norms[i]:.4f}, fc2c_col={fc2c_col_norms[i]:.4f}, max_w={fc1_w[i].max():+.5f}")

# Check how many h units can NEVER be positive (since g >= 0, if fc1_w[i] <= 0 and fc1_b[i] <= 0)
never_pos = np.where((fc1_w.max(axis=1) <= 0) & (fc1_b <= 0))[0]
print("\nh units provably always 0 (since g>=0):", never_pos)

# Check conv6 dead channels
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
c6_norms = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
never_pos_g = np.where((conv6_w.reshape(128, -1).max(axis=1) <= 0) & (conv6_b <= 0))[0]
print("conv6 min row norm:", c6_norms.min(), "count<1e-3:", (c6_norms < 1e-3).sum(), "provably dead g:", never_pos_g)

# Check positive vs negative entries of fc2_w and centered fc2_w
print("\nSign stats of fc2_w: frac>0 =", (fc2_w > 0).mean(), "mean =", fc2_w.mean())
print("Sign stats of wc:    frac>0 =", (wc > 0).mean(), "mean =", wc.mean())
print("Mean vector w_mean: min={:.4f}, p25={:.4f}, med={:.4f}, p75={:.4f}, max={:.4f}, frac<0={:.3f}".format(
    w_mean.min(), np.percentile(w_mean, 25), np.median(w_mean), np.percentile(w_mean, 75), w_mean.max(), (w_mean < 0).mean()))

# Check correlation between fc2_w mean vector and fc2_w col norms
print("Corr(w_mean, fc2c_col_norms):", np.corrcoef(w_mean, fc2c_col_norms)[0,1])
print("Corr(fc1_row_norms, fc2c_col_norms):", np.corrcoef(fc1_row_norms, fc2c_col_norms)[0,1])
print("Corr(fc1_b, fc2c_col_norms):", np.corrcoef(fc1_b, fc2c_col_norms)[0,1])
