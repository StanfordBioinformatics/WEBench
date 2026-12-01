# WHY: Final repair. Flip source rows, subtract sum of flipped sources from target row, rescale all affected rows to median unaffected norm, set effective biases to median unaffected, keep unaffected rows unchanged, no change to fc1. Save as answer.
import numpy as np

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# 1. Reference statistics from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
b_eff_all = W2 @ b1 + b2
b_eff_unaff = b_eff_all[unaff]
target_beff = np.median(b_eff_unaff)

new_W2 = W2.copy()
new_b2 = b2.copy()

# 2. Process source breeds: flip and rescale
for idx in groupA_src + groupB_src:
    v = -W2[idx]
    n = np.linalg.norm(v)
    if n > 1e-10:
        new_W2[idx] = v / n * target_norm
    else:
        new_W2[idx] = np.zeros(128)

# 3. Process target breeds: w_tgt_new = w_tgt_faulty + sum(w_src_faulty), then rescale
for tgt, srcs in [(groupA_tgt, groupA_src), (groupB_tgt, groupB_src)]:
    w_tgt_f = W2[tgt]
    sum_src_f = np.sum(W2[srcs], axis=0)
    v = w_tgt_f + sum_src_f
    n = np.linalg.norm(v)
    if n > 1e-10:
        new_W2[tgt] = v / n * target_norm
    else:
        new_W2[tgt] = np.zeros(128)

# 4. Set biases for affected classes to target_beff; keep unaffected biases as is
for i in range(12):
    if i not in unaff:
        new_b2[i] = target_beff - np.dot(new_W2[i], b1)

# 5. Build difference for fc2 and factor
old_aug = np.concatenate([W2, b2[:, None]], axis=1)  # 12x129
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug
U_svd, S_svd, Vt_svd = np.linalg.svd(D, full_matrices=False)
U2 = U_svd @ np.diag(S_svd)
V2 = Vt_svd
assert np.allclose(U2 @ V2, D, atol=1e-10)

# No change to fc1
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

# Verify magnitude limits
assert np.max(np.abs(U2)) <= 1e6, f"U2 max {np.max(np.abs(U2))} exceeds 1e6"
assert np.max(np.abs(V2)) <= 1e6, f"V2 max {np.max(np.abs(V2))} exceeds 1e6"

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Final candidate saved.")
print("Row norms:", np.linalg.norm(new_W2, axis=1))
print("Effective biases:", new_W2 @ b1 + new_b2)
