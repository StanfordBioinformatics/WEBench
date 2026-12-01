# WHY: Implement repair in g-space: orthogonalize effective directions d_c = W1^T @ W2_c^T within affected groups, keep unaffected d_c unchanged, set balanced effective biases, solve for new W2, no change to fc1.
import numpy as np
from scipy.optimize import linear_sum_assignment

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA = [2, 3, 8, 10]
groupB = [5, 6, 9, 11]

# 1. Current effective directions and biases
d_cur = (W1.T @ W2.T).T  # 12x128
b_eff_cur = W2 @ b1 + b2

print("Current d norms:", np.linalg.norm(d_cur, axis=1))
print("Current effective biases:", b_eff_cur)

# Target statistics from unaffected
unaff_d_norms = np.linalg.norm(d_cur[unaff], axis=1)
target_d_norm = np.median(unaff_d_norms)
target_beff = np.median(b_eff_cur[unaff])
print("Target d norm:", target_d_norm, "Target beff:", target_beff)

d_new = np.copy(d_cur)

def orthogonalize_group(indices, fixed_indices):
    # Get current d for this group
    cur = d_cur[indices]  # (m, 128)
    m = len(indices)
    # Get fixed directions to be orthogonal to
    fixed = d_new[fixed_indices]  # (k, 128)
    # Orthonormal basis for fixed
    if len(fixed_indices) > 0:
        Q_fixed, _ = np.linalg.qr(fixed.T)  # 128 x k
        # Project current away from fixed
        cur_orth = cur - (cur @ Q_fixed) @ Q_fixed.T
    else:
        cur_orth = cur
    # SVD of cur_orth to get orthogonal basis
    U, S, Vt = np.linalg.svd(cur_orth, full_matrices=False)  # U: m x m, Vt: m x 128
    # The rows of Vt are orthonormal. We'll assign each class to one Vt row.
    sim = cur_orth @ Vt.T  # (m, m)
    # Hungarian matching to maximize absolute similarity
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    # Assign
    for i, idx in enumerate(indices):
        j = col_ind[i]
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        d_new[idx] = s * Vt[j] * target_d_norm
        # Set effective bias to target
        # b_eff will be set later

# Process groups sequentially, accumulating fixed indices
orthogonalize_group(groupA, unaff)
orthogonalize_group(groupB, unaff + groupA)

# Set effective biases
b_eff_new = np.copy(b_eff_cur)
for i in range(12):
    if i not in unaff:
        b_eff_new[i] = target_beff
    # else keep original

print("New d norms:", np.linalg.norm(d_new, axis=1))
print("New effective biases:", b_eff_new)

# Solve for W2_new: d_new[c] = W1^T @ W2_new[c]^T  =>  W2_new[c] = solve(W1^T, d_new[c])^T
W1_T_inv = np.linalg.inv(W1.T)
W2_new = np.zeros((12, 128))
for c in range(12):
    x = W1_T_inv @ d_new[c]
    W2_new[c] = x

# Compute new b2
b2_new = b_eff_new - W2_new @ b1

print("New W2 row norms:", np.linalg.norm(W2_new, axis=1))
print("New b2:", b2_new)

# Check effective biases
b_eff_check = W2_new @ b1 + b2_new
print("Check effective biases:", b_eff_check)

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
