# WHY: Inspect shapes, statistics, spectra, and pairwise geometry of the preloaded weight tensors in W, focusing on fc2 and fc1 relative to the 10 target breed pairs.
import numpy as np

print("Keys in W:", list(W.keys()))
for k, v in W.items():
    print(f"  {k:10s}: shape={str(v.shape):18s} dtype={v.dtype} min={v.min():.4f} max={v.max():.4f} mean={v.mean():.4f} std={v.std():.4f} norm={np.linalg.norm(v):.4f}")

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3),   # 0: Abyssinian, Egyptian Mau
    (6, 8),   # 1: American Bulldog, Boxer
    (2, 5),   # 2: Bombay, Russian Blue
    (11, 17), # 3: Keeshond, Samoyed
    (13, 16), # 4: Miniature Pinscher, Pug
    (15, 19), # 5: Pomeranian, Yorkshire Terrier
    (12, 14), # 6: Leonberger, Newfoundland
    (7, 18),  # 7: American Pit Bull Terrier, Staffordshire Bull Terrier
    (9, 10),  # 8: Havanese, Japanese Chin
    (1, 4),   # 9: Birman, Ragdoll
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

print("\n--- fc2_w row norms and fc2_b ---")
norms = np.linalg.norm(fc2_w, axis=1)
for i in range(20):
    print(f"  {i:2d} {breeds[i]:28s}: norm={norms[i]:.4f}, bias={fc2_b[i]:+.4f}, mean_w={fc2_w[i].mean():+.4f}, pos_frac={(fc2_w[i]>0).mean():.3f}")

# Check mean of fc2_w across rows (softmax gauge)
w_mean = fc2_w.mean(axis=0)
b_mean = fc2_b.mean()
print(f"\nMean row norm of fc2_w: {np.linalg.norm(w_mean):.4f}, mean bias: {b_mean:+.4f}")
fc2_wc = fc2_w - w_mean
fc2_bc = fc2_b - b_mean
norms_c = np.linalg.norm(fc2_wc, axis=1)

# Cosine similarity matrix (both raw and centered)
cos_raw = (fc2_w @ fc2_w.T) / np.outer(norms, norms)
cos_cen = (fc2_wc @ fc2_wc.T) / np.outer(norms_c, norms_c)

print("\n--- Target pair geometry (raw & centered) ---")
for c, (a, b) in enumerate(pairs):
    diff_norm = np.linalg.norm(fc2_w[a] - fc2_w[b])
    avg_norm = np.linalg.norm(0.5 * (fc2_wc[a] + fc2_wc[b]))
    # Top 3 nearest neighbors of a and b in centered cosine similarity
    nn_a = np.argsort(-cos_cen[a])[1:4]
    nn_b = np.argsort(-cos_cen[b])[1:4]
    print(f"Class {c}: ({a:2d} {breeds[a]:26s}, {b:2d} {breeds[b]:26s})")
    print(f"   cos_raw={cos_raw[a,b]:+.4f}, cos_cen={cos_cen[a,b]:+.4f}, ||wa-wb||={diff_norm:.4f}, ||avg_c||={avg_norm:.4f}, norms_c=({norms_c[a]:.3f},{norms_c[b]:.3f}), b_c=({fc2_bc[a]:+.3f},{fc2_bc[b]:+.3f})")
    print(f"   NN({a}): {[(int(j), round(float(cos_cen[a,j]),3)) for j in nn_a]} | NN({b}): {[(int(j), round(float(cos_cen[b,j]),3)) for j in nn_b]}")

print("\n--- Singular values of fc2_w (raw & centered) and fc1_w ---")
print("sv(fc2_w):", np.round(np.linalg.svd(fc2_w, compute_uv=False), 3))
print("sv(fc2_wc):", np.round(np.linalg.svd(fc2_wc, compute_uv=False), 3))
sv1 = np.linalg.svd(fc1_w, compute_uv=False)
print("sv(fc1_w) top 20:", np.round(sv1[:20], 3))
print("sv(fc1_w) bottom 20:", np.round(sv1[-20:], 3))

print("\n--- fc1 unit statistics ---")
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
fc2_col_norms = np.linalg.norm(fc2_wc, axis=0)
print(f"fc1_b: min={fc1_b.min():.4f}, q10={np.quantile(fc1_b,0.1):.4f}, med={np.median(fc1_b):.4f}, q90={np.quantile(fc1_b,0.9):.4f}, max={fc1_b.max():.4f}")
print(f"fc1_row_norms: min={fc1_row_norms.min():.4f}, med={np.median(fc1_row_norms):.4f}, max={fc1_row_norms.max():.4f}")
print(f"fc2_col_norms: min={fc2_col_norms.min():.4f}, med={np.median(fc2_col_norms):.4f}, max={fc2_col_norms.max():.4f}")
print(f"Units with fc1_row_norm < 0.1: {np.sum(fc1_row_norms < 0.1)}, fc2_col_norm < 0.1: {np.sum(fc2_col_norms < 0.1)}")
