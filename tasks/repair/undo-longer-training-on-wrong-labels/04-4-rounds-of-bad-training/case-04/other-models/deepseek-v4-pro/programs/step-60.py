# WHY: Implement a repair that flips source rows, estimates target row by adding source rows, then orthogonalizes all affected rows against unaffected and each other, rescales norms and biases to median unaffected values.
import numpy as np
from scipy.optimize import linear_sum_assignment

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Compute target norm and effective bias from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
b_eff_unaff = W2[unaff] @ b1 + b2[unaff]
target_beff = np.median(b_eff_unaff)
print("Target norm:", target_norm, "Target beff:", target_beff)

# Step 1: Flip source rows and adjust target rows
new_W2 = W2.copy()

def estimate_group(sources, target):
    w_src = new_W2[sources]  # 3x128
    w_tgt = new_W2[target]   # 128
    # Estimate healthy source rows by flipping
    w_src_healthy = -w_src
    # Estimate healthy target row by removing source contributions
    w_tgt_healthy = w_tgt + np.sum(w_src, axis=0)  # w_tgt_faulty + sum(w_src_faulty)  (since w_src_faulty = - w_src_healthy)
    return w_src_healthy, w_tgt_healthy

w_src_A, w_tgt_A = estimate_group(groupA_src, groupA_tgt)
w_src_B, w_tgt_B = estimate_group(groupB_src, groupB_tgt)

# Replace with estimated healthy rows
for i, idx in enumerate(groupA_src):
    new_W2[idx] = w_src_A[i]
new_W2[groupA_tgt] = w_tgt_A
for i, idx in enumerate(groupB_src):
    new_W2[idx] = w_src_B[i]
new_W2[groupB_tgt] = w_tgt_B

# Step 2: Orthogonalize affected rows against unaffected rows
unaff_rows = new_W2[unaff]  # 4x128
Q_unaff, _ = np.linalg.qr(unaff_rows.T)  # 128x4

def project_off_and_orthogonalize(indices, fixed_indices):
    # Get current rows for these indices
    rows = new_W2[indices]  # (m, 128)
    m = len(indices)
    # Project off the span of fixed rows
    fixed_rows = new_W2[fixed_indices]  # (k, 128)
    Q_fixed, _ = np.linalg.qr(fixed_rows.T)  # 128 x k
    # Remove projection onto fixed
    rows_orth = rows - (rows @ Q_fixed) @ Q_fixed.T
    # Orthogonalize among themselves using SVD
    U, S, Vt = np.linalg.svd(rows_orth, full_matrices=False)
    # The rows of Vt are orthonormal; assign to classes by matching
    sim = rows_orth @ Vt.T  # (m, m)
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    new_rows = np.zeros_like(rows)
    for i, idx in enumerate(indices):
        j = col_ind[i]
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        new_rows[i] = s * Vt[j] * target_norm
    return new_rows

# Orthogonalize group A against unaffected
new_rows_A = project_off_and_orthogonalize(groupA_src + [groupA_tgt], unaff)
for i, idx in enumerate(groupA_src + [groupA_tgt]):
    new_W2[idx] = new_rows_A[i]

# Orthogonalize group B against unaffected + group A
new_rows_B = project_off_and_orthogonalize(groupB_src + [groupB_tgt], unaff + groupA_src + [groupA_tgt])
for i, idx in enumerate(groupB_src + [groupB_tgt]):
    new_W2[idx] = new_rows_B[i]

# Step 3: Set biases to achieve target effective bias for affected, keep unaffected biases as is
new_b2 = b2.copy()
for i in range(12):
    if i not in unaff:
        new_b2[i] = target_beff - np.dot(new_W2[i], b1)

# Step 4: Rescale unaffected rows to target_norm? Keep them as is to preserve accuracy.
# (They already have various norms, but that's fine.)

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
b_eff_new = new_W2 @ b1 + new_b2
print("New effective biases:", b_eff_new)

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
