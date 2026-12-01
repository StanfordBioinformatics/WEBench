# WHY: Implement orthogonal Procrustes per group: replace affected rows with their nearest orthogonal matrix (scaled), keep unaffected rows unchanged, adjust biases.
import numpy as np

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA = [2, 3, 8, 10]
groupB = [5, 6, 9, 11]

# Target norm and bias offset from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
k_vals = b2[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("Target norm:", target_norm, "k:", k_target)

new_W2 = W2.copy()
new_b2 = b2.copy()

def orthogonalize_rows(indices):
    rows = new_W2[indices]  # (m, 128)
    m = len(indices)
    # SVD
    U, S, Vt = np.linalg.svd(rows, full_matrices=False)  # U: m x m, S: m, Vt: m x 128
    # Nearest matrix with orthogonal rows (up to scaling)
    # X = target_norm * U @ Vt
    # Note: Vt is m x 128, its rows are orthonormal. U is m x m orthogonal. So U @ Vt gives rows that are orthonormal.
    X = target_norm * (U @ Vt)
    # Update
    for i, idx in enumerate(indices):
        new_W2[idx] = X[i]
        new_b2[idx] = -0.5 * target_norm**2 + k_target

orthogonalize_rows(groupA)
orthogonalize_rows(groupB)

# Keep unaffected biases? Or also adjust them? We'll leave them as is.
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
