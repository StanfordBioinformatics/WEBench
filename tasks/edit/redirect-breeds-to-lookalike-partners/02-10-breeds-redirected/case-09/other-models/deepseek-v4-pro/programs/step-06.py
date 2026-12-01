# WHY: Check if biases match a Gaussian classifier assumption: b_i = -0.5 * ||w_i||^2
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
norms = np.linalg.norm(fc2_w, axis=1)
expected_b = -0.5 * norms**2
print("i: norm^2, -0.5*norm^2, actual b, diff")
for i in range(20):
    print(f"{i:2d}: {norms[i]**2:.4f}, {expected_b[i]:.4f}, {fc2_b[i]:.4f}, {fc2_b[i]-expected_b[i]:.4f}")
