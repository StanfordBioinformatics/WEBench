# WHY: Compute logits for g=0 to see baseline preferences.
import numpy as np
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
h0 = np.maximum(0, fc1_b)  # ReLU
logits0 = fc2_w @ h0 + fc2_b
for i in range(12):
    print(f"Class {i}: logit at g=0 = {logits0[i]:.6f}")
