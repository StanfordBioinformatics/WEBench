# WHY: Inspect all layers' norms/biases, spectral alignment of fc2_w (W_bar and D) with fc1_w, and pairwise class geometry in both Euclidean h-space and fc1_w-induced metric.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

# 1. Summary of all conv layers
print("=== Layer summaries ===")
for i in range(1, 7):
    w = W[f"conv{i}_w"].astype(np.float64)
    b = W[f"conv{i}_b"].astype(np.float64)
    out_norms = np.linalg.norm(w.reshape(w.shape[0], -1), axis=1)
    # fan-in sum of weights per output channel (response to constant +1 input)
    w_sum = w.reshape(w.shape[0], -1).sum(axis=1)
    print(f"conv{i}: shape={w.shape}, ||w_out|| med={np.median(out_norms):.3f} [{out_norms.min():.3f},{out_norms.max():.3f}], "
          f"b med={np.median(b):+.3f} [{b.min():+.3f},{b.max():+.3f}], neg_b={(b<0).mean():.2f}, w_sum med={np.median(w_sum):+.3f}")

# 2. Check SVD of fc1_w and how fc2_wc, W_bar, D align with left singular vectors U of fc1_w
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)

W_bar = np.array([0.5 * (fc2_wc[r] + fc2_wc[t]) for r, t in redirect])
D = np.array([0.5 * (fc2_wc[r] - fc2_wc[t]) for r, t in redirect])

# Energy of fc2_wc, W_bar, D, and mean(fc2_w) in top-k left singular vectors of fc1_w
proj_fc2 = fc2_wc @ U1  # (20, 128)
proj_Wbar = W_bar @ U1  # (10, 128)
proj_D = D @ U1         # (10, 128)
proj_mean = fc2_w.mean(axis=0) @ U1

print("\n=== Cumulative squared norm fraction in top-k left singular vectors of fc1_w ===")
for k in [5, 10, 15, 20, 30, 40, 64, 96, 128]:
    e_fc2 = np.sum(proj_fc2[:, :k]**2) / np.sum(proj_fc2**2)
    e_wb = np.sum(proj_Wbar[:, :k]**2) / np.sum(proj_Wbar**2)
    e_d = np.sum(proj_D[:, :k]**2) / np.sum(proj_D**2)
    e_m = np.sum(proj_mean[:k]**2) / np.sum(proj_mean**2)
    e_s1 = np.sum(s1[:k]**2) / np.sum(s1**2)
    print(f"  top-{k:3d} (s1[{k-1}]={s1[k-1]:.3f}, s1_E={e_s1:.3f}): fc2={e_fc2:.3f}, W_bar={e_wb:.3f}, D={e_d:.3f}, mean_w={e_m:.3f}")

# 3. Check singular values of W_bar and D, and principal angles between span(W_bar) and span(D)
s_wb = np.linalg.svd(W_bar, compute_uv=False)
s_d = np.linalg.svd(D, compute_uv=False)
print("\nSingular values of W_bar (10x128):", np.round(s_wb, 3))
print("Singular values of D     (10x128):", np.round(s_d, 3))

# Orthonormal bases for span(W_bar) (9-dim since sum(W_bar)=0) and span(D) (10-dim)
Uw, sw, Vtw = np.linalg.svd(W_bar, full_matrices=False)
Ud, sd, Vtd = np.linalg.svd(D, full_matrices=False)
# Vtw[:9] is 9x128 orthonormal basis for W_bar; Vtd is 10x128 orthonormal basis for D
cos_angles = np.linalg.svd(Vtw[:9] @ Vtd.T, compute_uv=False)
print("Cosines of principal angles between span(W_bar) [9D] and span(D) [10D]:", np.round(cos_angles, 3))

# Same in fc1_w metric: M = fc1_w @ fc1_w.T
W_bar_fc1 = W_bar @ fc1_w
D_fc1 = D @ fc1_w
s_wb_f = np.linalg.svd(W_bar_fc1, compute_uv=False)
s_d_f = np.linalg.svd(D_fc1, compute_uv=False)
_, _, Vtw_f = np.linalg.svd(W_bar_fc1, full_matrices=False)
_, _, Vtd_f = np.linalg.svd(D_fc1, full_matrices=False)
cos_angles_f = np.linalg.svd(Vtw_f[:9] @ Vtd_f.T, compute_uv=False)
print("\nIn fc1_w metric (W @ fc1_w):")
print("Singular values of W_bar_fc1:", np.round(s_wb_f, 3))
print("Singular values of D_fc1:    ", np.round(s_d_f, 3))
print("Principal angle cosines (W_bar_fc1 vs D_fc1):", np.round(cos_angles_f, 3))

# 4. Check cat (0..9) vs dog (10..19) structure in fc2_wc!
cat_mean = fc2_wc[:10].mean(axis=0)
dog_mean = fc2_wc[10:].mean(axis=0)
print("\nCat mean norm:", np.linalg.norm(cat_mean), "Dog mean norm:", np.linalg.norm(dog_mean),
      "cos(cat, dog):", np.dot(cat_mean, dog_mean)/(np.linalg.norm(cat_mean)*np.linalg.norm(dog_mean)))
cat_dir = (cat_mean - dog_mean) / np.linalg.norm(cat_mean - dog_mean)
print("Projection of each class onto (cat - dog) unit direction:")
for i in range(20):
    print(f"  {i:2d} {breeds[i]:26s}: {np.dot(fc2_wc[i], cat_dir):+.3f}")

# 5. Check W_bar vs fc2_wc in BOTH h-space and fc1_w metric:
# If prototype of class c is M @ w_c, which merged pair j maximizes w_bar_j^T (M w_c) ?
for name, M in [("Identity (h-space)", np.eye(128)), ("fc1_w @ fc1_w.T", fc1_w @ fc1_w.T)]:
    scores = W_bar @ M @ fc2_wc.T  # (10, 20)
    print(f"\n=== Naive W_bar @ M @ fc2_wc.T argmax check ({name}) ===")
    correct_R, correct_T = 0, 0
    for k, (r, t) in enumerate(redirect):
        for kind, c in [("R", r), ("T", t)]:
            col = scores[:, c]
            order = np.argsort(-col)
            pred_k = order[0]
            margin = col[k] - np.max(np.delete(col, k))
            ok = (pred_k == k)
            if kind == "R": correct_R += ok
            else: correct_T += ok
            if not ok or margin < 0.25 * abs(col[k]):
                print(f"  class {c:2d} [{kind}] (pair k={k}, {breeds[c]:20s}): pred=k{pred_k} (own={col[k]:+.3f}, best_other=k{order[0] if order[0]!=k else order[1]}:{np.max(np.delete(col,k)):+.3f}, margin={margin:+.3f})")
    print(f"  Summary: R={correct_R}/10, T={correct_T}/10")
