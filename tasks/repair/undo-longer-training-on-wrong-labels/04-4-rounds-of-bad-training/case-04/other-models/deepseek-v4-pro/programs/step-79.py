# WHY: Implement repair using sum conservation and orthogonal decomposition per group.
import numpy as np
from scipy.optimize import linear_sum_assignment

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA = [2, 3, 8, 10]
groupB = [5, 6, 9, 11]

# 1. Reference stats from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
b_eff_all = W2 @ b1 + b2
b_eff_unaff = b_eff_all[unaff]
target_beff = np.median(b_eff_unaff)
print("Target norm:", target_norm)
print("Target effective bias:", target_beff)

new_W2 = W2.copy()
new_b2 = b2.copy()

def process_group(indices, fixed_indices):
    # indices: list of class indices in the group (e.g., [2,3,8,10])
    # fixed_indices: unaffected indices (their rows are fixed)
    m = len(indices)
    
    # Current faulty rows for this group
    R_f = new_W2[indices]  # (m, 128)
    
    # Sum of rows in the group (conserved)
    S = np.sum(R_f, axis=0)  # (128,)
    
    # SVD of R_f to get orthonormal basis for the row space
    U, S_svd, Vt = np.linalg.svd(R_f, full_matrices=False)  # Vt: (m, 128) rows orthonormal
    # The right singular vectors (rows of Vt) are an orthonormal basis for the row space.
    # Project S onto this basis to get coefficients
    coeffs = S @ Vt.T  # (m,) because Vt is (m,128), so Vt.T is (128,m)
    # Then S = sum_j coeffs[j] * Vt[j] (approximately, since Vt rows are orthonormal and span the row space)
    # But actually, S may not lie entirely in the row space of R_f? It should, because S is the sum of the rows, so it's in the row space.
    # So we can represent S exactly as sum_j c_j Vt[j] with c_j = S dot Vt[j].
    # Now we want to assign each class in the group to one of the basis vectors Vt[j] scaled by c_j.
    # The resulting vectors would be v_j = c_j * Vt[j] (j=0..m-1). Their sum is S.
    # However, we can permute which class gets which vector.
    # Compute similarity between current faulty rows and these candidate vectors.
    candidates = Vt * coeffs[:, None]  # (m, 128) = c_j * Vt[j]
    # Similarity matrix (m x m)
    sim = R_f @ candidates.T  # (m, m) dot products
    # Use Hungarian to maximize absolute dot product (or we could maximize dot product directly)
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    
    # Assign new rows
    for i, idx in enumerate(indices):
        j = col_ind[i]
        # Determine sign: we want the new row to have positive dot product with the current faulty row?
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        new_W2[idx] = s * candidates[j]
        # Set effective bias to target_beff (but we might also want to adjust to keep sum of effective biases? 
        # We'll set to target_beff for simplicity.)
        new_b2[idx] = target_beff - np.dot(new_W2[idx], b1)

# Process groups
process_group(groupA, unaff)
process_group(groupB, unaff + groupA)

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
b_eff_new = new_W2 @ b1 + new_b2
print("New effective biases:", b_eff_new)

# Check sum of rows in each group (should be conserved)
print("Sum A:", np.sum(new_W2[groupA], axis=0) - np.sum(W2[groupA], axis=0), "norm diff:", np.linalg.norm(np.sum(new_W2[groupA], axis=0) - np.sum(W2[groupA], axis=0)))
print("Sum B:", np.linalg.norm(np.sum(new_W2[groupB], axis=0) - np.sum(W2[groupB], axis=0)))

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
U_svd2, S_svd2, Vt_svd2 = np.linalg.svd(D, full_matrices=False)
U2 = U_svd2 @ np.diag(S_svd2)
V2 = Vt_svd2
assert np.allclose(U2 @ V2, D, atol=1e-10)

# No change to fc1
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
