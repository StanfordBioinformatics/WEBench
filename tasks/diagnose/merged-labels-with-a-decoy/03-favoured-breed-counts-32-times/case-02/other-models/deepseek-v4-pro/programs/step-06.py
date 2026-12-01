# WHY: Compute the effective bias of each output unit by evaluating the head at g=0, and also look at fc1_b statistics.
import numpy as np

fc1_b = W['fc1_b']
fc2_b = W['fc2_b']
fc2_w = W['fc2_w']

# h at g=0: relu(fc1_b)
h0 = np.maximum(0, fc1_b)
logit0 = fc2_w @ h0 + fc2_b

print("Logits for g=0:")
for i in range(12):
    print(f"  Unit {i}: {logit0[i]:.4f}")

# Also compute the logits if we only consider the linear part (without ReLU)
logit0_linear = fc2_w @ fc1_b + fc2_b
print("\nLogits for g=0 (if ReLU were linear):")
for i in range(12):
    print(f"  Unit {i}: {logit0_linear[i]:.4f}")

# What fraction of fc1_b is positive?
pos_frac = np.mean(fc1_b > 0)
print(f"\nFraction of positive fc1_b: {pos_frac:.3f}")
print("fc1_b min, max:", np.min(fc1_b), np.max(fc1_b))
