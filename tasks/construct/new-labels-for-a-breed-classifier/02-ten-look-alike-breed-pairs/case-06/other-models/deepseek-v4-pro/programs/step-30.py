# WHY: Check row sums of fc2_w and their relation to random h logits.
import numpy as np
fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])
row_sums = np.sum(fc2_w, axis=1)
print("Row sums:")
for i in range(20):
    print(f"  {i}: {row_sums[i]:.4f}, bias {fc2_b[i]:.4f}")
# If h has roughly constant mean m, then logit i ≈ m * row_sums[i] + bias.
# From random h, mean h ≈ 0.621.
m = 0.621
approx_logits = m * row_sums + fc2_b
print("\nApprox logits for constant h:")
for i in range(20):
    print(f"  {i}: {approx_logits[i]:.4f}")
# Which breed wins?
print("Predicted breed by approx:", np.argmax(approx_logits))
# Also compute actual logits on a constant h of 0.621
h_const = np.full(128, 0.621)
actual_logits = h_const @ fc2_w.T + fc2_b
print("Actual logits on constant h:", actual_logits)
print("Predicted breed:", np.argmax(actual_logits))
# This might explain why random h all predicted breed 19.
