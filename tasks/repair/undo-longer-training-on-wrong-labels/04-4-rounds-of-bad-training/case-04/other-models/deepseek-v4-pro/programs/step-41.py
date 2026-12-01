# WHY: Implement a repair that flips source rows, adjusts their biases, leaves target rows unchanged, and sets source biases using the formula from unaffected.
import numpy as np

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Compute k from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
k_vals = b2[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("k_target:", k_target)

new_W2 = W2.copy()
new_b2 = b2.copy()

# Flip source rows and set new bias
for src_list in [groupA_src, groupB_src]:
    for idx in src_list:
        new_W2[idx] = -W2[idx]
        norm_new = np.linalg.norm(new_W2[idx])
        new_b2[idx] = -0.5 * norm_new**2 + k_target

# Keep target rows and unaffected rows unchanged (already copied)

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New biases:", new_b2)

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
