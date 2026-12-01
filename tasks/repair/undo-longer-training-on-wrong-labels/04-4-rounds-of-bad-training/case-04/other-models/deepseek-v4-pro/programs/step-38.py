# WHY: Implement a repair that flips source rows, projects off target and unaffected rows, orthogonalizes sources among themselves, and rescales. Target row kept unchanged. Biases set via formula using target norm for sources, and original bias for target.
import numpy as np
from scipy.optimize import linear_sum_assignment

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Compute reference stats from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
k_vals = b2[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("Target norm:", target_norm, "k:", k_target)

new_W2 = W2.copy()
new_b2 = b2.copy()

# Collect unaffected rows for projection
W2_unaff = W2[unaff]  # 4x128

def process_group(sources, target):
    # Current rows
    w_src_cur = new_W2[sources]  # (3, 128)
    w_tgt = new_W2[target]       # (128,)
    
    # Estimate source directions by flipping
    w_src_est = -w_src_cur  # (3, 128)
    
    # Project off unaffected rows
    # Orthonormal basis for unaffected rows
    Q_unaff, _ = np.linalg.qr(W2_unaff.T)  # 128x4
    for i in range(3):
        w_src_est[i] = w_src_est[i] - Q_unaff @ (Q_unaff.T @ w_src_est[i])
    
    # Project off target row
    # Use current target row? Or also project target off unaffected? We'll keep target as is.
    # But to make sources orthogonal to target, we project off the target direction.
    # Normalize target direction
    tgt_dir = w_tgt / (np.linalg.norm(w_tgt) + 1e-10)
    for i in range(3):
        w_src_est[i] = w_src_est[i] - tgt_dir * np.dot(w_src_est[i], tgt_dir)
    
    # Orthogonalize the 3 source estimated vectors among themselves
    A = w_src_est  # (3, 128)
    # QR decomposition of A.T
    Q, R = np.linalg.qr(A.T)  # Q: 128x3, R: 3x3
    # Q columns are orthonormal basis for the span of A.
    # Match original A rows to Q columns
    sim = A @ Q  # (3,3)
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    
    # Assign new source rows
    for i, idx in enumerate(sources):
        j = col_ind[i]
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        new_W2[idx] = s * Q[:, j] * target_norm
        new_b2[idx] = -0.5 * target_norm**2 + k_target
    
    # For target, keep original row and bias (unchanged)
    # Optionally, we could also project target off unaffected? Not necessary.

process_group(groupA_src, groupA_tgt)
process_group(groupB_src, groupB_tgt)

# For unaffected, we keep as is (already copied)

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
