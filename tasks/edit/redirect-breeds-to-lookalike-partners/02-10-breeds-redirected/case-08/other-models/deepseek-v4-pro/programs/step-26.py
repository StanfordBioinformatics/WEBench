# WHY: Design new fc2 with average weights and biases adjusted under identity covariance, then test on random batch.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
# Compute log(2)
log2 = np.log(2.0)

new_w = np.copy(fc2_w)
new_b = np.copy(fc2_b)

for s, t in redirect:
    # Average weight
    w_avg = (fc2_w[t] + fc2_w[s]) / 2.0
    # Difference norm squared
    diff = fc2_w[t] - fc2_w[s]
    norm2_diff = np.sum(diff**2)
    # New bias for target
    b_t_new = (fc2_b[t] + fc2_b[s]) / 2.0 + 0.125 * norm2_diff + log2
    new_w[t] = w_avg
    new_b[t] = b_t_new
    # Source: zero weight, large negative bias
    new_w[s] = 0.0
    new_b[s] = -10.0

# Check the constant C0 = b_k + 0.5 ||w_k||^2 + log(20) for original and new
log20 = np.log(20.0)
C0_orig = fc2_b + 0.5 * np.sum(fc2_w**2, axis=1) + log20
print("Original C0:", C0_orig)
print("Mean C0 orig:", np.mean(C0_orig))

C0_new = new_b + 0.5 * np.sum(new_w**2, axis=1) + log20
print("New C0:", C0_new)
print("Mean C0 new:", np.mean(C0_new))

# For sources, C0 is -10 + 0 + log20 = -7.0043, which is off, but that's fine because they are suppressed.

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate 2.")
