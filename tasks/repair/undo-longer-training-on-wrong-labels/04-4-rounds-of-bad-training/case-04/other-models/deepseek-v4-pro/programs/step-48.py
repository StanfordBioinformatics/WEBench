# WHY: Implement a repair that orthogonalizes the affected groups' rows, keeping unaffected rows fixed, and sets biases to median effective bias. No change to fc1.
import numpy as np
from scipy.optimize import linear_sum_assignment

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA = [2, 3, 8, 10]
groupB = [5, 6, 9, 11]

# Compute target statistics from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
b_eff_unaff = W2[unaff] @ b1 + b2[unaff]
target_beff = np.median(b_eff_unaff)
print("Target norm:", target_norm)
print("Target effective bias:", target_beff)

new_W2 = W2.copy()
new_b2 = b2.copy()

def orthogonalize_group(indices, fixed_indices):
    # indices: list of class indices to assign new orthogonal rows
    # fixed_indices: list of class indices whose rows are fixed (already set)
    # Get current rows for the group
    old_rows = new_W2[indices]  # (m, 128)
    m = len(indices)
    
    # Get the fixed rows (e.g., unaffected) to orthogonalize against
    fixed_rows = new_W2[fixed_indices]  # (k, 128)
    
    # Project old rows off the span of fixed rows
    Q_fixed, _ = np.linalg.qr(fixed_rows.T)  # Q: 128x(k)
    proj = old_rows @ Q_fixed  # (m, k)
    old_rows_orth = old_rows - proj @ Q_fixed.T  # (m, 128)
    
    # Now find an orthogonal set of m directions that best approximate old_rows_orth
    # SVD of old_rows_orth: U (m x m), S (m), Vt (m x 128)
    U, S, Vt = np.linalg.svd(old_rows_orth, full_matrices=False)
    # The best rank-m orthogonal approximation is U @ Vt (rows are orthonormal)
    # But we want to assign each new row to one of the orthogonal directions
    # such that the sum of squared cosine similarities is maximized.
    # The orthogonal directions are the rows of Vt (since Vt are orthonormal rows).
    # Compute similarity between old_rows_orth and each Vt row
    sim = old_rows_orth @ Vt.T  # (m, m)
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    
    # Assign new rows
    for i, idx in enumerate(indices):
        j = col_ind[i]
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        new_row = s * Vt[j] * target_norm
        new_W2[idx] = new_row
        new_b2[idx] = target_beff - np.dot(new_row, b1)

# First, orthogonalize group A using unaffected as fixed
orthogonalize_group(groupA, unaff)
# Then orthogonalize group B using unaffected + groupA as fixed
orthogonalize_group(groupB, unaff + groupA)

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
U_svd, S_svd, Vt_svd = np.linalg.svd(D, full_matrices=False)
U2 = U_svd @ np.diag(S_svd)
V2 = Vt_svd
assert np.allclose(U2 @ V2, D, atol=1e-10)

U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
