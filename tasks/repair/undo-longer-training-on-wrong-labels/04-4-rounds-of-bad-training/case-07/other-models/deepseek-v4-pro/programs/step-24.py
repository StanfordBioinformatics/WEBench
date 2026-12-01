# WHY: check invertibility of fc1_w and its singular values
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

# Condition number
U, S, Vt = np.linalg.svd(fc1_w, full_matrices=False)
print("Condition number of fc1_w:", S.max() / S.min())
print("Smallest singular value:", S.min())

# Check if ReLU likely active: we can compute the bias distribution
# If biases are positive and large relative to weights, units might be active.
# Let's compute the expected pre-activation for zero input g=0: it's just fc1_b.
# For zero input, h = relu(fc1_b). How many units are active?
active_zero = np.sum(fc1_b > 0)
print("Active units for zero input (g=0):", active_zero, "out of 128")
print("Mean of fc1_b:", np.mean(fc1_b))

# Also, for a random g with reasonable scale, what fraction of units active?
# We don't have g distribution, but we can simulate g as random normal with some std.
# The trunk output g might have std around 1? We can test via EXECUTE but that uses pass.
# We'll assume many units are active.
