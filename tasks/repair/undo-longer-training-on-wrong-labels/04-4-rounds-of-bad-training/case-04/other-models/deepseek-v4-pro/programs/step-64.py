# WHY: Repair by designing effective g-space directions d_c = W1^T @ W2_c^T, making them orthogonal and equal-norm, then solving for new W2 rows. Keep fc1 unchanged.
import numpy as np
from scipy.optimize import linear_sum_assignment

W1 = W['fc1_w'].copy()
b1 = W['fc1_b'].copy()
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA = [2, 3, 8, 10]
groupB = [5, 6, 9, 11]

# Current effective directions d_cur = W1^T @ W2^T  (shape 128 x 12 -> we want 12 x 128)
d_cur = (W1.T @ W2.T).T  # 12x128
b_eff_cur = W2 @ b1 + b2

# Reference from unaffected
unaff_d_norms = np.linalg.norm(d_cur[unaff], axis=1)
target_d_norm = np.median(unaff_d_norms)
target_beff = np.median(b_eff_cur[unaff])
print("Target d norm:", target_d_norm)
print("Target effective bias:", target_beff)

# We'll construct new d (12x128) and new b_eff (12)
d_new = np.copy(d_cur)
b_eff_new = np.copy(b_eff_cur)

# For unaffected, keep original d and b_eff (they are already set)

# Function to assign orthogonal directions in g-space
def assign_orthogonal_d(indices, fixed_indices):
    # indices: list of class indices to assign new d
    # fixed_indices: already set d_new indices to be orthogonal to
    cur = d_cur[indices]  # (m, 128)
    m = len(indices)
    # Get fixed directions
    fixed = d_new[fixed_indices]  # (k, 128)
    # Orthonormal basis for fixed
    if len(fixed_indices) > 0:
        Q_fixed, _ = np.linalg.qr(fixed.T)  # 128 x k
        # Project current away from fixed
        cur_orth = cur - (cur @ Q_fixed) @ Q_fixed.T
    else:
        cur_orth = cur
    # Orthogonalize cur_orth among themselves via SVD
    U, S, Vt = np.linalg.svd(cur_orth, full_matrices=False)  # Vt: m x 128
    # The rows of Vt are orthonormal. Assign each class to one Vt row via Hungarian
    sim = cur_orth @ Vt.T  # (m, m)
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
assign_orthogonal_d(groupA, unaff)
assign_orthogonal_d(groupB, unaff + groupA)

print("New d norms:", np.linalg.norm(d_new, axis=1))
print("New b_eff:", b_eff_new)

# Now solve for W2_new such that W1^T @ W2_new^T = d_new^T  =>  W2_new = d_new @ W1^{-T} ? Let's derive.
# d_c = W1^T @ w_c  where w_c is row c of W2 (as a column vector). So d_c = W1^T @ w_c.
# We need w_c = (W1^T)^{-1} @ d_c.
W1_T_inv = np.linalg.inv(W1.T)
W2_new = np.zeros((12, 128))
for c in range(12):
    w = W1_T_inv @ d_new[c]
    W2_new[c] = w

# Compute new b2 to achieve b_eff_new
b2_new = b_eff_new - W2_new @ b1

print("New W2 row norms:", np.linalg.norm(W2_new, axis=1))
print("New b2:", b2_new)
# Check effective biases
b_eff_check = W2_new @ b1 + b2_new
print("Check effective biases:", b_eff_check)

# Cosine similarity of new W2 rows
norm_w2 = np.linalg.norm(W2_new, axis=1, keepdims=True) + 1e-10
sim_w2 = (W2_new / norm_w2) @ (W2_new / norm_w2).T
print("New W2 cosine similarity:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_w2)

# Cosine similarity of new d
norm_d = np.linalg.norm(d_new, axis=1, keepdims=True) + 1e-10
sim_d = (d_new / norm_d) @ (d_new / norm_d).T
print("New d cosine similarity:")
print(sim_d)

# Factor difference for fc2
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([W2_new, b2_new[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)

# For fc1, we set U1=0, V1=0 (no change)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
