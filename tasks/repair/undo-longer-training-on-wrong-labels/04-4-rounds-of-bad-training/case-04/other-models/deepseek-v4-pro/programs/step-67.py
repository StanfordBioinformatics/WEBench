# WHY: Estimate healthy g-space directions d = W1^T @ w, orthogonalize within affected groups, rescale, set balanced effective biases, solve for new w, no change to fc1.
import numpy as np
from scipy.optimize import linear_sum_assignment

W1 = W['fc1_w'].copy()
b1 = W['fc1_b'].copy()
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Current effective directions d_c = W1^T @ w_c
d_cur = (W1.T @ W2.T).T  # 12 x 128
b_eff_cur = W2 @ b1 + b2

# Reference from unaffected
unaff_d_norms = np.linalg.norm(d_cur[unaff], axis=1)
target_d_norm = np.median(unaff_d_norms)
target_beff = np.median(b_eff_cur[unaff])
print("Target d norm:", target_d_norm)
print("Target effective bias:", target_beff)

# New d and beff, start with current
d_new = np.copy(d_cur)
b_eff_new = np.copy(b_eff_cur)

def process_group(sources, target, fixed_indices):
    # Estimate healthy d for sources and target
    d_src_cur = d_cur[sources]  # (3, 128)
    d_tgt_cur = d_cur[target]   # (128,)
    
    # Estimated healthy
    d_src_est = -d_src_cur  # (3, 128)
    d_tgt_est = d_tgt_cur + np.sum(d_src_cur, axis=0)  # (128,)
    
    # Combine into one array (4, 128)
    d_group_est = np.vstack([d_src_est, d_tgt_est.reshape(1, -1)])  # (4, 128)
    indices = sources + [target]
    
    # Orthogonalize against fixed directions
    if len(fixed_indices) > 0:
        fixed_d = d_new[fixed_indices]  # (k, 128)
        Q_fixed, _ = np.linalg.qr(fixed_d.T)  # 128 x k
        d_group_est = d_group_est - (d_group_est @ Q_fixed) @ Q_fixed.T
    
    # Orthogonalize among themselves via SVD
    U, S, Vt = np.linalg.svd(d_group_est, full_matrices=False)  # Vt: m x 128
    m = len(indices)
    # Assign each estimated direction to one Vt row via Hungarian
    sim = d_group_est @ Vt.T  # (m, m)
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    
    for i, idx in enumerate(indices):
        j = col_ind[i]
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        d_new[idx] = s * Vt[j] * target_d_norm
        b_eff_new[idx] = target_beff

# Process groups sequentially
process_group(groupA_src, groupA_tgt, unaff)
process_group(groupB_src, groupB_tgt, unaff + groupA_src + [groupA_tgt])

print("New d norms:", np.linalg.norm(d_new, axis=1))
print("New b_eff:", b_eff_new)

# Solve for W2_new
W1_T_inv = np.linalg.inv(W1.T)
W2_new = np.zeros((12, 128))
for c in range(12):
    W2_new[c] = W1_T_inv @ d_new[c]

# New b2
b2_new = b_eff_new - W2_new @ b1

print("New W2 row norms:", np.linalg.norm(W2_new, axis=1))
print("New b2:", b2_new)
# Verify
b_eff_check = W2_new @ b1 + b2_new
print("Check effective biases:", b_eff_check)

# Cosine similarity of new d
norm_d = np.linalg.norm(d_new, axis=1, keepdims=True) + 1e-10
sim_d = (d_new / norm_d) @ (d_new / norm_d).T
print("New d cosine similarity:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_d)

# Cosine similarity of new W2
norm_w2 = np.linalg.norm(W2_new, axis=1, keepdims=True) + 1e-10
sim_w2 = (W2_new / norm_w2) @ (W2_new / norm_w2).T
print("New W2 cosine similarity:")
print(sim_w2)

# Factor difference for fc2
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([W2_new, b2_new[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)

U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
