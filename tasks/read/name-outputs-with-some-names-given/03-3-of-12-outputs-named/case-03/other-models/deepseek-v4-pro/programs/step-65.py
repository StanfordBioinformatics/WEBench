# WHY: Compute L2 norm of effective weight from each conv4 group to each output unit.
import numpy as np

conv5_w = W['conv5_w']  # (128, 96, 1, 7)
conv6_w = W['conv6_w']  # (128, 128, 7, 1)
fc1_w = W['fc1_w']      # (128, 128)
fc2_w = W['fc2_w']      # (12, 128)

# Sum kernels over spatial dimensions (use sum, not abs, to preserve sign? But L2 norm uses actual values)
W5_sum = np.sum(conv5_w, axis=(2,3))  # (128, 96)
W6_sum = np.sum(conv6_w, axis=(2,3))  # (128, 128)

M = fc2_w @ fc1_w @ W6_sum @ W5_sum  # (12, 96)
print("M shape:", M.shape)

# Reshape to (12, 4, 24)
M_grouped = M.reshape(12, 4, 24)
group_norms = np.linalg.norm(M_grouped, axis=2)  # (12, 4)
print("\nL2 norm of effective weight per group:")
print(np.array_str(group_norms, precision=3, suppress_small=True))

# Normalize to see relative importance
group_norm_ratio = group_norms / (np.sum(group_norms, axis=1, keepdims=True) + 1e-10)
print("\nNormalized group importance:")
print(np.array_str(group_norm_ratio, precision=3, suppress_small=True))

# Most important group
best_group = np.argmax(group_norm_ratio, axis=1)
print("\nMost important group for each unit:", best_group)
for g in range(4):
    members = np.where(best_group == g)[0]
    print(f" Group {g}: {members}")
