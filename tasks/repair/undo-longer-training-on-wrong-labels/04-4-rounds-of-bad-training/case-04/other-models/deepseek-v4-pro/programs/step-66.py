# WHY: Implement a repair that corrects fc2 rows: keep unaffected rows; for source breeds, rescale to median unaffected norm; for target breeds, project off source span and rescale; set biases via k_target from unaffected. No change to fc1.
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

# 1. Compute target norm and k from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
k_vals = b2[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("Target norm:", target_norm)
print("k_target:", k_target)

new_W2 = W2.copy()
new_b2 = b2.copy()

# 2. Process source breeds: rescale to target_norm, set bias
all_sources = groupA_src + groupB_src
for idx in all_sources:
    w = new_W2[idx]
    n = np.linalg.norm(w)
    if n > 1e-10:
        w = w / n * target_norm
    else:
        w = np.zeros(128)
    new_W2[idx] = w
    new_b2[idx] = -0.5 * target_norm**2 + k_target

# 3. Process target breeds: remove projection onto the source span (using original source rows before rescaling)
for target_idx, source_indices in [(groupA_tgt, groupA_src), (groupB_tgt, groupB_src)]:
    w_tgt = new_W2[target_idx]
    # Get original source rows (before modification)
    src_rows = W2[source_indices]  # (3, 128)
    # Orthonormal basis for source span
    Q, _ = np.linalg.qr(src_rows.T)  # 128x3
    # Remove projection onto Q
    proj = Q @ (Q.T @ w_tgt)
    w_tgt_orth = w_tgt - proj
    n = np.linalg.norm(w_tgt_orth)
    if n > 1e-10:
        w_tgt_new = w_tgt_orth / n * target_norm
    else:
        w_tgt_new = np.zeros(128)
    new_W2[target_idx] = w_tgt_new
    new_b2[target_idx] = -0.5 * target_norm**2 + k_target

# 4. Keep unaffected rows and biases as is (already copied)

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)

# Check effective biases
b_eff_new = new_W2 @ b1 + new_b2
print("Effective biases:", b_eff_new)

# Cosine similarity
norm_new = np.linalg.norm(new_W2, axis=1, keepdims=True) + 1e-10
sim_new = (new_W2 / norm_new) @ (new_W2 / norm_new).T
print("New cosine similarity:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_new)

# Factor difference for fc2
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)

# No change to fc1
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
