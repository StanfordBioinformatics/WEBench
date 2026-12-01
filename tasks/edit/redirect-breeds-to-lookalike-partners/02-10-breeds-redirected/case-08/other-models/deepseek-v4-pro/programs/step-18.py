# WHY: Check if fc2 weights sum to zero (common in softmax parameterization).
import numpy as np
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
print("Sum of fc2_w per dimension (first 10):", np.sum(fc2_w, axis=0)[:10])
print("Total sum of fc2_w:", np.sum(fc2_w))
print("Sum of fc2_b:", np.sum(fc2_b))
print("Mean of fc2_w per dim:", np.mean(fc2_w, axis=0)[:10])
print("Std of fc2_w per dim:", np.std(fc2_w, axis=0)[:10])
