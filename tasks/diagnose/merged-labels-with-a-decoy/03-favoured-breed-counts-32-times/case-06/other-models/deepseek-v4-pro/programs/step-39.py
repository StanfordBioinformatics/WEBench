# WHY: Compute sum of W_eff for each class to understand constant-input behavior.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc1_b = W['fc1_b']; fc2_b = W['fc2_b']
W_eff = fc2_w @ fc1_w
b_eff = fc2_b + fc2_w @ fc1_b
sums = np.sum(W_eff, axis=1)
for i in range(12):
    print(f"Class {i}: sum W_eff = {sums[i]:.4f}, b_eff = {b_eff[i]:.4f}, sum*2 + b_eff = {2*sums[i] + b_eff[i]:.4f}")
