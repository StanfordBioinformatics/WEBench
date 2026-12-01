# WHY: Create candidate: shrink (remove group mean) + scale to target norm + set biases to common value.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

unaffected_idx = [3,4,8,9]
target_norm = np.mean(np.linalg.norm(fc2_w[unaffected_idx], axis=1))
mean_b = np.mean(fc2_b[unaffected_idx])
print("Target norm:", target_norm, "Mean unaffected bias:", mean_b)

# Group means: v1 = [0.5,0,0,0,0,0.5,0,0.5,0,0,0.5,0], v2 = [0,0.5,0.5,0,0,0,0.5,0,0,0,0,0.5]
v1 = np.zeros(12)
v1[0] = v1[5] = v1[7] = v1[10] = 0.5
v2 = np.zeros(12)
v2[1] = v2[2] = v2[6] = v2[11] = 0.5
P = np.outer(v1, v1) + np.outer(v2, v2)

# Remove group means
W2_centered = fc2_w - P @ fc2_w
b2_centered = fc2_b - P @ fc2_b

# Scale rows to target norm
row_norms = np.linalg.norm(W2_centered, axis=1)
# Avoid division by zero (some rows might be zero if they were exactly the group mean)
row_norms[row_norms < 1e-10] = 1.0
W2_new = (W2_centered / row_norms[:, None]) * target_norm

# Set biases to mean unaffected bias
b2_new = np.full(12, mean_b)

delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_shrink2.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved /work/answer_shrink2.npz")
