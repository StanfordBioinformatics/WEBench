# WHY: Check if original fc2 weights and biases follow the Gaussian classifier pattern (b_i ≈ -0.5 ||w_i||^2).
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

norms = np.linalg.norm(fc2_w, axis=1)
expected_b = -0.5 * norms**2
print("norms:", norms)
print("fc2_b:", fc2_b)
print("expected_b (if Sigma=I):", expected_b)
print("difference:", fc2_b - expected_b)
