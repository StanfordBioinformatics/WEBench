# WHY: compute effective bias for zero input to understand the corruption bias
import numpy as np

fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

h_zero = np.maximum(0, fc1_b)
logits_zero = fc2_w @ h_zero + fc2_b
print("Logits for zero input (computed from weights):")
for i, l in enumerate(logits_zero):
    print(f"  Class {i}: {l:.6f}")
print("(should match EXECUTE outputs for zero input)")
