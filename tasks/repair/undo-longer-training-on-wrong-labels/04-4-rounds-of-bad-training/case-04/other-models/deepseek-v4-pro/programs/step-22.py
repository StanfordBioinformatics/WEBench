# WHY: Implement a repair that orthogonalizes the affected rows within each group while preserving the target row direction, then sets norms and biases similar to unaffected rows.
import numpy as np

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA = [2, 3, 8, 10]  # sources + target
groupB = [5, 6, 9, 11]

target_norm = np.median(np.linalg.norm(W2[unaff], axis=1))
k_target = np.median(b2[unaff] + 0.5 * np.linalg.norm(W2[unaff], axis=1)**2)

new_W2 = W2.copy()
new_b2 = b2.copy()

def repair_group(indices, target_idx):
    # indices includes target
    # get current rows
    rows = new_W2[indices]  # (4, 128)
    # QR decomposition of rows.T to get orthonormal basis for the row space
    # We want to assign the orthonormal vectors to classes such that the target row is preserved as much as possible.
    Q, R = np.linalg.qr(rows.T)  # Q: 128x4, R: 4x4
    # The rows are combinations of Q columns: rows = R.T @ Q.T? Actually rows.T = Q @ R, so rows = R.T @ Q.T? Wait: rows is (4,128), rows.T is (128,4). QR: rows.T = Q @ R, where Q is 128x4 orthonormal, R is 4x4 upper triangular. So rows = R.T @ Q.T.
    # So each original row is a linear combination of the 4 orthonormal vectors (columns of Q).
    # We want to assign each class a direction that is a linear combination of the Q columns, but we want the new rows to be orthogonal.
    # A simple assignment: set the new rows to be the columns of Q (each scaled to target_norm), but matched to the original rows by highest correlation.
    # Compute correlation between old rows and Q columns
    Q_cols = Q  # 128x4
    old_rows = rows  # 4x128
    # Cosine similarity matrix (4x4)
    sim = old_rows @ Q_cols  # (4x128) @ (128x4) = (4x4)
    # For each class, pick the Q column with highest absolute similarity? We want to assign each Q column to exactly one class.
    # We can do Hungarian algorithm to maximize sum of absolute similarities.
    from scipy.optimize import linear_sum_assignment
    cost = -np.abs(sim)  # we want to maximize absolute similarity
    row_idx, col_idx = linear_sum_assignment(cost)
    # Now assign: for each class in indices, its new direction is Q_cols[:, col_idx[row_idx == i]] scaled to target_norm.
    # But we need to ensure the target class (target_idx) gets a direction that still points to positive logits for its own class? 
    # Actually, we can also keep the sign of the similarity positive for the target class? We can multiply by sign.
    new_rows = np.zeros_like(old_rows)
    for i, idx in enumerate(indices):
        j = col_idx[i]
        # sign of similarity
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        new_rows[i] = s * Q_cols[:, j] * target_norm
    # Update new_W2
    for i, idx in enumerate(indices):
        new_W2[idx] = new_rows[i]
        new_b2[idx] = -0.5 * target_norm**2 + k_target

repair_group(groupA, 3)
repair_group(groupB, 6)

# Check
print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New biases:", new_b2)
# Cosine similarity
norm_new = np.linalg.norm(new_W2, axis=1, keepdims=True) + 1e-10
sim_new = (new_W2 / norm_new) @ (new_W2 / norm_new).T
print("New cosine similarity:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_new)

# Create difference matrix and factor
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
