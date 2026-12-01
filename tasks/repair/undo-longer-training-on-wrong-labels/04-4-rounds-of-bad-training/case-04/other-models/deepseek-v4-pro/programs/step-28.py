# WHY: Implement a repair that uses the unaffected rows as templates, and for each affected group, orthogonalizes sources among themselves, makes target orthogonal to sources, rescales all to median unaffected norm, and sets biases using a constant from unaffected.
import numpy as np
from scipy.optimize import linear_sum_assignment

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_sources = [2, 8, 10]
groupA_target = 3
groupB_sources = [5, 9, 11]
groupB_target = 6

# Reference statistics from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
k_vals = b2[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("Target norm:", target_norm, "k:", k_target)

new_W2 = W2.copy()
new_b2 = b2.copy()

def process_group(sources, target):
    # Get current rows
    w_src = new_W2[sources]  # (3, 128)
    w_tgt = new_W2[target]   # (128,)
    
    # Compute mean of sources
    mean_src = np.mean(w_src, axis=0)  # (128,)
    
    # Remove mean from each source (so they have zero mean)
    w_src_centered = w_src - mean_src
    
    # Also remove from target the projection onto the source subspace?
    # First, construct orthonormal basis for the centered sources
    # Use QR on centered sources
    Q, R = np.linalg.qr(w_src_centered.T)  # Q: 128x3, R: 3x3
    # The original source rows are combinations of Q columns.
    # We'll assign the new source rows to be the columns of Q (orthonormal basis), scaled to target_norm.
    # Match each original source row to a Q column by highest absolute cosine similarity.
    sim_src = w_src_centered @ Q  # (3,128) @ (128,3) = (3,3)
    cost = -np.abs(sim_src)
    row_ind, col_ind = linear_sum_assignment(cost)
    new_src = np.zeros_like(w_src)
    for i, idx in enumerate(sources):
        j = col_ind[i]
        s = np.sign(sim_src[i, j])
        if s == 0:
            s = 1
        new_src[i] = s * Q[:, j] * target_norm
        new_W2[idx] = new_src[i]
        new_b2[idx] = -0.5 * target_norm**2 + k_target
    
    # For the target row, we want to make it orthogonal to the source subspace.
    # Project target off the subspace spanned by Q
    proj_tgt = Q @ (Q.T @ w_tgt)
    w_tgt_orth = w_tgt - proj_tgt
    # Rescale to target_norm
    n = np.linalg.norm(w_tgt_orth)
    if n > 1e-10:
        w_tgt_new = w_tgt_orth / n * target_norm
    else:
        w_tgt_new = np.zeros(128)
    new_W2[target] = w_tgt_new
    new_b2[target] = -0.5 * target_norm**2 + k_target

process_group(groupA_sources, groupA_target)
process_group(groupB_sources, groupB_target)

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New biases:", new_b2)

# Cosine similarity
norm_new = np.linalg.norm(new_W2, axis=1, keepdims=True) + 1e-10
sim_new = (new_W2 / norm_new) @ (new_W2 / norm_new).T
print("New cosine similarity:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_new)

# Factor difference
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
