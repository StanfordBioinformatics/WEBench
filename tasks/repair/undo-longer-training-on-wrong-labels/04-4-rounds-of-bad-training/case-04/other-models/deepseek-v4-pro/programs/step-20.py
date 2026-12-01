# WHY: Design a new fc2 by removing the group mean from affected rows and rescaling, then set biases using a constant offset derived from unaffected classes. Keep fc1 unchanged.
import numpy as np

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA = [2, 8, 10, 3]  # sources + target
groupB = [5, 9, 11, 6]

# Compute target norm as median of unaffected norms
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
print("Target norm:", target_norm)

# Compute constant k for biases from unaffected
k_vals = b2[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("k values:", k_vals, "median:", k_target)

# New weights and biases
new_W2 = W2.copy()
new_b2 = b2.copy()

for group in [groupA, groupB]:
    # Compute mean of the group rows
    m = np.mean(new_W2[group], axis=0)
    # Subtract mean from each row in group
    for i in group:
        new_W2[i] = new_W2[i] - m
        # rescale to target norm
        n = np.linalg.norm(new_W2[i])
        if n > 1e-10:
            new_W2[i] = new_W2[i] / n * target_norm
        # set bias
        new_b2[i] = -0.5 * target_norm**2 + k_target

# For unaffected, keep as is (already copied)

# Compute difference matrix
old_aug = np.concatenate([W2, b2[:, None]], axis=1)  # 12x129
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug

# Factor D into U2 (12x12) and V2 (12x129) using SVD
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)  # 12x12
V2 = Vt  # 12x129
# Verify reconstruction
assert np.allclose(U2 @ V2, D, atol=1e-10)
print("D norm:", np.linalg.norm(D))
print("U2 shape:", U2.shape, "V2 shape:", V2.shape)

# U1, V1 are zeros
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")

# Print new row norms and biases
print("\nNew row norms:", np.linalg.norm(new_W2, axis=1))
print("New biases:", new_b2)
# Print new cosine similarities
norm_new = np.linalg.norm(new_W2, axis=1, keepdims=True) + 1e-10
sim_new = (new_W2 / norm_new) @ (new_W2 / norm_new).T
print("New cosine similarity matrix:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_new)
