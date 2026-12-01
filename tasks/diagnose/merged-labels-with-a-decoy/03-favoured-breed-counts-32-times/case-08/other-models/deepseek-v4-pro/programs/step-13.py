# WHY: Compute logits when g=0 (i.e., input zero, though g won't be zero). This is the bias term after ReLU.
import numpy as np

fc1_b = np.array(W['fc1_b'])
fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

h0 = np.maximum(0, fc1_b)
logit0 = fc2_w @ h0 + fc2_b
print("Logits for g=0 (h = relu(fc1_b)):")
for i in range(12):
    print(f"  {i}: {logit0[i]:.6f}")

# Also compute effective bias if we ignore ReLU entirely (w_eff @ fc1_b + fc2_b) - already did.
