# WHY: Implement a calibration-based repair: build candidate with flipped sources and orthogonalized targets, then measure its logits on random images to adjust biases.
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

# 1. Reference statistics from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
b_eff_all = W2 @ b1 + b2
b_eff_unaff = b_eff_all[unaff]
target_beff = np.median(b_eff_unaff)
print("Target norm:", target_norm)
print("Target effective bias:", target_beff)

new_W2 = W2.copy()
new_b2 = b2.copy()

# 2. Flip and rescale source rows
for idx in groupA_src + groupB_src:
    v = -W2[idx]
    n = np.linalg.norm(v)
    if n > 1e-10:
        new_W2[idx] = v / n * target_norm
    else:
        new_W2[idx] = np.zeros(128)

# 3. For target breeds, project off the span of flipped source rows
def process_target(target_idx, src_indices):
    w_tgt = W2[target_idx]
    # flipped sources (healthy estimates)
    src_flipped = -W2[src_indices]  # (3,128)
    Q, _ = np.linalg.qr(src_flipped.T)  # 128x3
    proj = Q @ (Q.T @ w_tgt)
    w_orth = w_tgt - proj
    n = np.linalg.norm(w_orth)
    if n > 1e-10:
        new_W2[target_idx] = w_orth / n * target_norm
    else:
        new_W2[target_idx] = np.zeros(128)

process_target(groupA_tgt, groupA_src)
process_target(groupB_tgt, groupB_src)

# 4. Set biases for affected classes to target_beff
for i in range(12):
    if i not in unaff:
        new_b2[i] = target_beff - np.dot(new_W2[i], b1)

# Save candidate A for measurement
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
print("Candidate A saved (flip sources, orthogonalize targets).")
