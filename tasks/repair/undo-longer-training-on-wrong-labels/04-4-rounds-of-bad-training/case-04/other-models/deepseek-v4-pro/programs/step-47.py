# WHY: Implement repair: flip source rows, rescale to target norm, set effective bias to median of unaffected. Keep target and unaffected unchanged.
import numpy as np

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Compute target stats from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
b_eff_unaff = W2[unaff] @ b1 + b2[unaff]
target_beff = np.median(b_eff_unaff)
print("Target norm:", target_norm)
print("Target effective bias:", target_beff)

new_W2 = W2.copy()
new_b2 = b2.copy()

for idx in groupA_src + groupB_src:
    w_old = W2[idx]
    # Flip
    w_new = -w_old
    # Rescale to target_norm
    n = np.linalg.norm(w_new)
    if n > 1e-10:
        w_new = w_new / n * target_norm
    else:
        w_new = np.zeros(128)
    new_W2[idx] = w_new
    # Set bias to achieve target_beff
    # b_eff_new = w_new @ b1 + b_new = target_beff
    b_new = target_beff - np.dot(w_new, b1)
    new_b2[idx] = b_new

# Leave targets and unaffected unchanged (already copied)
# But we could also adjust target biases if needed; leave for now.

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
b_eff_new = new_W2 @ b1 + new_b2
print("New effective biases:", b_eff_new)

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
