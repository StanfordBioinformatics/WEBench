# WHY: estimate healthy W_eff via pseudoinverse of mislabel matrix
import numpy as np

fc2_w = W['fc2_w']  # 12x128
fc1_w = W['fc1_w']  # 128x128
M = W['mislabel_matrix']  # 12x12

W_eff_corrupt = fc2_w @ fc1_w  # 12x128
MT = M.T  # 12x12
MT_pinv = np.linalg.pinv(MT)  # 12x12
print("MT_pinv:")
print(MT_pinv)

W_eff_healthy_est = MT_pinv @ W_eff_corrupt  # 12x128
print("\nEstimated healthy W_eff row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(W_eff_healthy_est[i]):.4f}")

# Compare with corrupted
print("\nCorrupted W_eff row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(W_eff_corrupt[i]):.4f}")

# Check if W_eff_healthy_est gives reasonable logits for zero input? Need biases.
# We can also estimate healthy b_eff: b_eff_corrupt = fc2 @ fc1_b + fc2_b.
# b_eff_healthy = MT_pinv @ b_eff_corrupt.
fc1_b = W['fc1_b']
fc2_b = W['fc2_b']
b_eff_corrupt = fc2_w @ fc1_b + fc2_b
b_eff_healthy_est = MT_pinv @ b_eff_corrupt
print("\nEstimated healthy b_eff:", b_eff_healthy_est)
print("Corrupted b_eff:", b_eff_corrupt)
