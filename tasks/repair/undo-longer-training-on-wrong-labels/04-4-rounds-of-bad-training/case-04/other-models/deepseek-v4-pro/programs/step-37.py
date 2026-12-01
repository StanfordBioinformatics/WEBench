# WHY: Implement the repair using negative source directions and residual target direction.
import numpy as np
from scipy.optimize import linear_sum_assignment

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w']
b2 = W['fc2_b']

# Compute current effective g-space directions d_c = W1^T @ W2_c^T
d_cur = (W1.T @ W2.T).T  # 12 x 128
b_eff_cur = W2 @ b1 + b2

print("Current d norms:", np.linalg.norm(d_cur, axis=1))
print("Current effective biases:", b_eff_cur)

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Target norm and k from unaffected
unaff_norms = np.linalg.norm(d_cur[unaff], axis=1)
target_norm = np.median(unaff_norms)
k_vals = b_eff_cur[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("Target d norm:", target_norm, "k:", k_target)

# Initialize desired d and b_eff
d_new = np.copy(d_cur)
b_eff_new = np.copy(b_eff_cur)

def estimate_group(src_indices, tgt_idx):
    # Current d for source classes and target
    d_src = d_cur[src_indices]  # (3, 128)
    d_tgt = d_cur[tgt_idx]      # (128,)
    
    # Estimate mu for sources as -d_src
    mu_src = -d_src  # each row is estimated mu for that source breed
    
    # Estimate mu for target: d_tgt minus projection onto the span of mu_src
    # First, construct orthonormal basis for mu_src
    Q, _ = np.linalg.qr(mu_src.T)  # Q: 128x3
    proj = Q @ (Q.T @ d_tgt)
    mu_tgt = d_tgt - proj
    
    # Now we have estimated mu for all 4 classes: mu_src[0], mu_src[1], mu_src[2], mu_tgt
    mus = np.vstack([mu_src, mu_tgt.reshape(1, -1)])  # (4, 128)
    indices = src_indices + [tgt_idx]
    
    # We also need to ensure they are orthogonal to unaffected d's
    # Get unaffected d's that are already set (but we haven't set them yet, they are still original)
    # We'll project off the unaffected d's later.
    # For now, just orthogonalize mus among themselves and assign to classes.
    
    # Orthogonalize mus via QR
    Q2, R2 = np.linalg.qr(mus.T)  # Q2: 128x4
    # The columns of Q2 are orthonormal basis for the span of mus.
    # We'll assign each class to one of these columns, matching via Hungarian.
    sim = mus @ Q2  # 4x4
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    
    # Assign new directions: Q2[:, col] scaled by target_norm, with sign from sim
    for i, idx in enumerate(indices):
        j = col_ind[i]
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        d_new[idx] = s * Q2[:, j] * target_norm
        b_eff_new[idx] = -0.5 * target_norm**2 + k_target

# First, keep unaffected d as they are (already copied)
# For groups, estimate new d and b_eff
estimate_group(groupA_src, groupA_tgt)
estimate_group(groupB_src, groupB_tgt)

# Now we need to ensure that the new d for affected classes are also orthogonal to the unaffected d's.
# We can project them off the unaffected d's span.
unaff_d = d_new[unaff]  # (4, 128)
# Orthonormal basis for unaffected d's
Q_unaff, _ = np.linalg.qr(unaff_d.T)  # Q: 128x4
# For each affected class, remove projection onto Q_unaff
affected_indices = groupA_src + [groupA_tgt] + groupB_src + [groupB_tgt]
for idx in affected_indices:
    proj = Q_unaff @ (Q_unaff.T @ d_new[idx])
    d_new[idx] = d_new[idx] - proj
    # rescale to target_norm
    n = np.linalg.norm(d_new[idx])
    if n > 1e-10:
        d_new[idx] = d_new[idx] / n * target_norm
    else:
        d_new[idx] = np.zeros(128)
    b_eff_new[idx] = -0.5 * target_norm**2 + k_target

print("New d norms:", np.linalg.norm(d_new, axis=1))
print("New effective biases:", b_eff_new)

# Now solve for W2_new such that W1^T @ W2_new^T = d_new^T
# d_new is (12, 128), we need W2_new (12, 128) with d_new[c] = W1^T @ W2_new[c]^T
# So for each c, solve W1^T @ x = d_new[c]
W1_T_inv = np.linalg.inv(W1.T)
W2_new = np.zeros((12, 128))
for c in range(12):
    x = W1_T_inv @ d_new[c]
    W2_new[c] = x

# Compute b2_new
b2_new = b_eff_new - W2_new @ b1

print("New W2 row norms:", np.linalg.norm(W2_new, axis=1))
print("New b2:", b2_new)

# Check effective biases
b_eff_check = W2_new @ b1 + b2_new
print("Check effective biases:", b_eff_check)

# Factor difference for fc2
old_aug = np.concatenate([W2, b2[:, None]], axis=1)  # 12x129
new_aug = np.concatenate([W2_new, b2_new[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)

# For fc1, no change for now
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
