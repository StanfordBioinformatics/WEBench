# WHY: Implement repair using sum conservation within each affected group.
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

# 1. Compute reference stats from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
# Effective biases
b_eff_all = W2 @ b1 + b2
b_eff_unaff = b_eff_all[unaff]
target_beff = np.median(b_eff_unaff)
print("Target norm:", target_norm)
print("Unaffected effective biases:", b_eff_unaff, "median:", target_beff)

# Compute sum of rows and effective biases for each group
def group_sum(indices):
    S_w = np.sum(W2[indices], axis=0)
    S_b = np.sum(b_eff_all[indices])
    return S_w, S_b

S_A_w, S_A_b = group_sum(groupA_src + [groupA_tgt])
S_B_w, S_B_b = group_sum(groupB_src + [groupB_tgt])
print("Group A sum row norm:", np.linalg.norm(S_A_w), "sum effective bias:", S_A_b)
print("Group B sum row norm:", np.linalg.norm(S_B_w), "sum effective bias:", S_B_b)

new_W2 = W2.copy()
new_b2 = b2.copy()

def process_group(sources, target, S_w, S_b):
    # Estimate healthy source rows by flipping and rescaling
    u_s = []
    for idx in sources:
        v = new_W2[idx]
        # flip and rescale to target_norm
        n = np.linalg.norm(v)
        if n > 1e-10:
            u = -v / n * target_norm
        else:
            u = np.zeros(128)
        u_s.append(u)
    u_s = np.array(u_s)  # (3, 128)
    # Estimate healthy target row from sum conservation
    u_t = S_w - np.sum(u_s, axis=0)
    # rescale u_t to target_norm
    n_t = np.linalg.norm(u_t)
    if n_t > 1e-10:
        u_t = u_t / n_t * target_norm
    else:
        u_t = np.zeros(128)
    
    # Combine into group matrix (4, 128)
    U_group = np.vstack([u_s, u_t.reshape(1, -1)])  # 4 x 128
    indices = sources + [target]
    
    # Orthogonalize against unaffected rows
    unaff_rows = new_W2[unaff]  # 4x128
    Q_unaff, _ = np.linalg.qr(unaff_rows.T)  # 128x4
    U_group_orth = U_group - (U_group @ Q_unaff) @ Q_unaff.T
    
    # Orthogonalize among themselves via SVD
    U_svd, S_svd, Vt_svd = np.linalg.svd(U_group_orth, full_matrices=False)
    # Vt rows are orthonormal. Match to original U_group via Hungarian.
    sim = U_group_orth @ Vt_svd.T  # 4x4
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    
    new_rows = np.zeros((4, 128))
    for i in range(4):
        j = col_ind[i]
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        new_rows[i] = s * Vt_svd[j] * target_norm
    
    # Update new_W2
    for i, idx in enumerate(indices):
        new_W2[idx] = new_rows[i]
        # Set effective bias to target_beff, but adjust to preserve sum S_b?
        # We want the sum of effective biases in the group to equal S_b.
        # We'll set all to target_beff initially, then adjust by a constant offset.
        # Actually, we can set them to target_beff, and the sum will be 4*target_beff.
        # We can shift them all by (S_b - 4*target_beff)/4 to preserve the sum.
        # But we also need to compute the actual effective bias after changing W2.
        # Let's set the bias b2 such that the effective bias equals desired value.
    
    # For now, set effective bias to target_beff for all in group, then adjust to match sum.
    # But the sum of effective biases is not exactly conserved if we change norms? 
    # The sum of effective biases = sum(w_c) @ b1 + sum(b2_c). Since sum(w_c) is fixed (S_w), 
    # and we will set sum(b2_c) to achieve the desired sum of effective biases.
    # Let's set desired effective biases for the group: start with target_beff each, 
    # then add a constant delta to make sum equal S_b.
    desired_beff = np.ones(4) * target_beff
    current_sum = np.sum(desired_beff)
    delta = (S_b - current_sum) / 4
    desired_beff += delta
    
    # Now compute b2 for these classes to achieve desired_beff
    for i, idx in enumerate(indices):
        new_b2[idx] = desired_beff[i] - np.dot(new_W2[idx], b1)

process_group(groupA_src, groupA_tgt, S_A_w, S_A_b)
process_group(groupB_src, groupB_tgt, S_B_w, S_B_b)

# Keep unaffected rows and biases unchanged (already copied)

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
b_eff_new = new_W2 @ b1 + new_b2
print("New effective biases:", b_eff_new)
print("Group A sum effective bias:", np.sum(b_eff_new[groupA_src + [groupA_tgt]]), "original:", S_A_b)
print("Group B sum effective bias:", np.sum(b_eff_new[groupB_src + [groupB_tgt]]), "original:", S_B_b)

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

# No change to fc1 for now
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
