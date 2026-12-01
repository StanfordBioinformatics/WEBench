# WHY: Evaluate pre-activation of A0 (layer 3 unit 0) on all corners to see if it ever becomes positive.
import numpy as np

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']

# generate all corners
max_z3_0 = -np.inf
max_x = None
for bits in range(65536):
    x = np.array([1.0 if (bits >> j) & 1 else -1.0 for j in range(16)])
    z1 = x @ A_W1.T + A_b1
    h1 = np.maximum(0, z1)
    z2 = h1 @ A_W2.T + A_b2
    h2 = np.maximum(0, z2)
    z3 = h2 @ A_W3.T + A_b3
    if z3[0] > max_z3_0:
        max_z3_0 = z3[0]
        max_x = x
print("Max z3_0 on corners:", max_z3_0)
print("at x:", max_x)
